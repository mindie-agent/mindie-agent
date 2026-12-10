# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cache handoff binding for prefill and decode.

[Role] Map published source ranges to physical destination shards and bind releases
  with exact integer half-open ``[start, end)`` byte intervals.
[Invariants] Handoff bytes and releases follow upstream-exact GQA/MLA/Mamba/Draft
  rank ownership and exact integer partition conservation.
[Timeouts & Locks] Finite spans and Engine dependencies for the current handoff.
[Side-Effect Policy] Queries endpoint memory and registers release callbacks on the
  shared Engine.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, TypeAlias, TypedDict, overload, runtime_checkable

from mindie_agent.sim.catalog.cache import gbsa_cache_layout, layer_cache_components
from mindie_agent.sim.catalog.cache_format import (
    _resolve_index_cache_format,
    cache_format,
    gqa_kv_formats,
)
from mindie_agent.sim.catalog.context_parallel import (
    cp_interleave,
    dcp_indexer_sharded,
    layer_dcp_degree,
    layer_dcp_factors,
)
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.workload_distribution import HandoffDemand
from mindie_agent.sim.prediction.runtime.engine_types import TaskSubmissionFields
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.hardware_links import disjoint_destination_rank_offset
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    plain_json_object,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec

from ..capacity import Memory
from ..disaggregated.ranges import (
    RowRange,
    address,
    canonical_physical_rank,
    exact_int_bytes,
    interleaved_token_runs,
    owned_runs,
    transfers_for_runs,
)
from ..engine import Engine, Event
from ..pd_connector import PDHandoff, PDTransfer
from ..topology import Topology

PublishedValue: TypeAlias = "str | int | float | bool | None | Mapping[Hashable, PublishedValue]"
PublishedRows: TypeAlias = Mapping[Hashable, PublishedValue]
_StorageKey = tuple[int, str, int]
PlaneBases: TypeAlias = dict[tuple[_StorageKey, tuple[int, str]], int]
_RankView = tuple[int, int, dict[str, int], RowRange, int]
_HeadManifest = tuple[int, int, dict[str, int], tuple[RowRange, ...], tuple[int, ...], int]
_RowManifest = tuple[int, int, tuple[RowRange, ...], int]
_RowSource = tuple[int, tuple[RowRange, ...], int]
_OwnerSpans = Sequence[RowRange]
_ReceiveStorage = Literal["alias_final", "staging"]
_TransferTier = Literal["hbm", "host"]


@runtime_checkable
class _ComponentVersions(Protocol):
    @property
    def component_versions(self) -> Mapping[tuple[int, str, int, str] | tuple[str, int, str], int]: ...


class _StageExecution(Protocol):
    @property
    def topology(self) -> Topology | _CohortStageTopology: ...


@dataclass(frozen=True, slots=True)
class _PlannedExecution:
    topology: _CohortStageTopology


class _TransferEmitter(Protocol):
    def __call__(
        self, source_rank: int, destination_rank: int, component: str, payload: int, /, *,
        source_stage: int, destination_stage: int, layer: int, source_span: RowRange,
        destination_span: RowRange, source_tokens: RowRange, destination_tokens: RowRange,
        tier: _TransferTier = "hbm", source_storage: str, destination_storage: str,
        source_component: str | None = None, destination_component: str | None = None,
        source_size: int, source_displacement: int = 0, destination_size: int,
        destination_displacement: int = 0, row_count: int = 1, source_stride_bytes: int = 0,
        destination_stride_bytes: int = 0, tokens_per_row: int = 1,
    ) -> None: ...


class _HandoffPlan(TypedDict):
    connector_kind: str
    hybrid_connector_valid: bool
    hybrid_connector_reason: str | None
    total_transfer_bytes: int
    unique_kv_bytes: int
    unique_state_bytes: int
    draft_kv_bytes: int
    draft_state_bytes: int
    hbm_transfer_bytes: int
    host_transfer_bytes: int
    per_layer_bytes: dict[int, int]
    tail_layer_bytes: int
    source_rank_bytes: dict[int, int]
    destination_rank_bytes: dict[int, int]
    destination_hbm_rank_bytes: dict[int, int]
    destination_host_rank_bytes: dict[int, int]
    unique_source_rank_bytes: dict[int, int]
    unique_source_rank_state_bytes: dict[int, int]
    destination_rank_offset: int
    source_ranks: tuple[int, ...]
    destination_ranks: tuple[int, ...]
    transfer_count: int
    transfers: tuple[PDTransfer, ...]


_NON_NEURAL_SPEC_METHODS = frozenset({"none", "ngram", "ngram_gpu"})

HEAD_COMPONENTS = frozenset({"gqa_kv", "window"})
ROW_COMPONENTS = frozenset({"mla_kv", "window", "compressed_kv", "index_k"})
_TOKEN_ADDITIVE_COMPONENTS = HEAD_COMPONENTS | ROW_COMPONENTS | frozenset({"gqa_k", "gqa_v"})
SHARDED_STATE_COMPONENTS = frozenset({"recurrent_state", "conv_state"})
TRANSIENT_STATE_COMPONENTS = frozenset({"replay_records", "state_transient"})
_CONV_PROJECTION_COUNT = 3


def resolve_and_validate_pd_connector(
    model_spec: ModelSpec,
    p_par: ParallelSpec,
    d_par: ParallelSpec,
    *,
    deployment_mode: str = "pd_disaggregated",
    connector_kind: str = "auto",
    disable_hybrid_kv_cache_manager: bool = False,
    p_pp_layer_partition: Sequence[int] = (),
) -> tuple[bool, str, str | None]:
    """Preserve the caller's connector label for reporting and adapter use."""
    return True, connector_kind if deployment_mode == "pd_disaggregated" else "none", None


def _local_head_spans(count: int, tp: int) -> tuple[RowRange, ...]:
    """Contiguous ``r // replicas`` KV-head ownership matching upstream ``push_worker.py``."""
    count = max(0, int(count))
    tp = max(1, int(tp))
    if count <= 0:
        return ()
    if max(count, tp) % min(count, tp) != 0:
        raise ModelingError(
            f"pd_handoff_unsupported_head_partition:heads={count},tp={tp}"
        )
    replicas = max(1, tp // count)
    local = max(1, count // tp)
    return tuple(
        ((r // replicas) * local, (r // replicas + 1) * local)
        for r in range(tp)
    )


def _upstream_rank_coord(index: int, parallel: ParallelSpec) -> int:
    """Upstream ``push_worker.py`` rank coordinate with PCP innermost."""
    tp = max(1, int(parallel.tp or 1))
    pcp = max(1, int(parallel.pcp or 1))
    idx = int(index)
    tp_i = idx % tp
    pcp_i = (idx // tp) % pcp
    dp_i = idx // (tp * pcp)
    return (dp_i * tp + tp_i) * pcp + pcp_i


def _token_span(memory: Memory, index: int, tokens: int) -> RowRange:
    """Actual half-open integer token rows owned by one physical rank."""
    tokens = max(0, int(tokens))
    owners = memory.rank_token_owners
    if owners is not None and 0 <= index < len(owners):
        lo, hi = owners[index]
        clipped_lo = max(0, min(tokens, int(lo)))
        clipped_hi = max(0, min(tokens, int(hi)))
        if index == len(owners) - 1:
            covered = sum(
                max(0, min(tokens, int(end)) - max(0, int(start)))
                for start, end in owners
            )
            if tokens > covered:
                clipped_hi = min(tokens, clipped_hi + (tokens - covered))
        return (clipped_lo, clipped_hi)
    parallel = memory.case.runtime.parallel
    cp = max(1, int(parallel.cp))
    if cp > 1:
        axis = _upstream_rank_coord(index, parallel) % cp
        return (tokens * axis // cp, tokens * (axis + 1) // cp)
    return (0, tokens)


def _head_token_span(
    index: int, tokens: int, head_spans: Sequence[RowRange], cp: int, *,
    total_ranks: int | None = None, parallel: ParallelSpec | None = None,
) -> RowRange:
    """Exact half-open integer token rows paired with one rank's contiguous head span."""
    tokens = max(0, int(tokens))
    cp = max(1, int(cp))
    if cp <= 1:
        return (0, tokens)
    if head_spans:
        tp = len(head_spans)
        distinct = len({(int(lo), int(hi)) for lo, hi in head_spans})
        rep_per_head = max(1, tp // max(1, distinct))
        if total_ranks is not None:
            outer_planes = max(1, int(total_ranks) // max(1, tp))
            slots_per_head = outer_planes * rep_per_head
            if slots_per_head < cp or slots_per_head % cp != 0:
                raise ModelingError(
                    f"pd_handoff_cp_slots_not_divisible:slots={slots_per_head},cp={cp}"
                )
        outer_slot = int(index) // tp
        intra_ord = (int(index) % tp) % rep_per_head
        axis = (outer_slot * rep_per_head + intra_ord) % cp
    elif parallel is not None:
        axis = _upstream_rank_coord(index, parallel) % cp
    else:
        axis = int(index) % cp
    return (tokens * axis // cp, tokens * (axis + 1) // cp)


def _uncovered_intervals(covered: Sequence[RowRange], lo: int, hi: int) -> Iterator[RowRange]:
    """Remaining half-open subranges of ``[lo, hi)`` after prior transfers."""
    index = max(0, bisect_right(covered, (lo, hi)) - 1)
    while index < len(covered):
        held_lo, held_hi = covered[index]
        if held_lo >= hi:
            break
        if held_lo > lo:
            yield lo, held_lo
        lo = max(lo, held_hi)
        if lo >= hi:
            return
        index += 1
    if lo < hi:
        yield lo, hi


def _published_for(
    published: PublishedRows | None, pool: str, request: str, layer: int, component: str,
) -> PublishedRows | None:
    """Read one named producer/output record supplied by T04/F-STATE."""
    if published is None:
        return None
    table = published.get(pool, published)
    if not isinstance(table, Mapping):
        return None
    for key in ((request, layer, component), (layer, component), component):
        value = table.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def _component_versions(memory: Memory, replica: int, request: str, layer: int, component: str) -> int:
    """Per-output version takes precedence when a ledger supplies one."""
    if isinstance(memory, _ComponentVersions):
        table = memory.component_versions
        for key in ((replica, request, layer, component), (request, layer, component)):
            value = table.get(key)
            if value is not None:
                return value
    return memory.request_versions.get((replica, request), 0)


@dataclass(frozen=True, slots=True)
class _ActiveDraftHandoff:
    """Resolved compatible neural draft cache contract for PD transfer."""

    kind: str
    inherited: bool
    eff_tokens: int
    p_draft_spec: DraftSpec
    d_draft_spec: DraftSpec
    p_draft_plans: tuple[LayerPlan, ...]
    d_draft_plans: tuple[LayerPlan, ...]
    p_row_bytes: int = 0
    d_row_bytes: int = 0
    p_sharded: bool = False
    d_sharded: bool = False


@dataclass(frozen=True, slots=True)
class PdExpectedDemand:
    """Authoritative integer handoff demand shared by sweep and live serving."""

    total_volume_bytes: int
    hbm_volume_bytes: int
    host_volume_bytes: int
    draft_kv_bytes: int
    draft_state_bytes: int
    decode_local_stage_bytes: tuple[float, ...]
    active_draft: _ActiveDraftHandoff | None
    decode_cohort_stage_bytes: tuple[tuple[float, ...], ...] = ()


def _spec_method_from_runtime(runtime: Software) -> str:
    method = declared_field(runtime.metadata, "spec_method")
    return method.value.strip().lower() if method.present and isinstance(method.value, str) else ""


def _resolve_active_draft_handoff(
    p_case: CaseSpec, d_case: CaseSpec, p_mem: Memory, d_mem: Memory, tokens: int,
) -> _ActiveDraftHandoff | None:
    """Resolve compatible neural draft cache transfer contract (0 for ngram/none)."""
    d_method = _spec_method_from_runtime(d_case.runtime)
    if d_method in _NON_NEURAL_SPEC_METHODS:
        return None
    d_kind = str(d_mem.draft_kind or "")
    if not d_kind:
        return None
    d_spec = optional_draft_spec(d_case.model, d_kind)
    if d_spec is None or int(d_spec.layers or 0) <= 0:
        return None
    p_method = _spec_method_from_runtime(p_case.runtime)
    p_kind = str(p_mem.draft_kind or "")
    p_spec = (
        optional_draft_spec(p_case.model, p_kind)
        if p_kind and p_method not in _NON_NEURAL_SPEC_METHODS
        else None
    )
    if p_spec is None or int(p_spec.layers or 0) <= 0:
        raise ModelingError("pd_handoff_missing_producer_draft_cache")
    if (
        int(p_spec.layers) != int(d_spec.layers)
        or str(p_spec.attention_kind) != str(d_spec.attention_kind)
    ):
        raise ModelingError(
            "pd_handoff_incompatible_draft_cache:"
            f"p=({p_spec.layers},{p_spec.attention_kind}),"
            f"d=({d_spec.layers},{d_spec.attention_kind})"
        )
    p_cap = int(p_mem._draft_context_cap(p_spec) or 0)
    d_cap = int(d_mem._draft_context_cap(d_spec) or 0)
    eff_tokens = int(tokens)
    if p_cap > 0:
        eff_tokens = min(eff_tokens, p_cap)
    if d_cap > 0:
        eff_tokens = min(eff_tokens, d_cap)
    if eff_tokens <= 0:
        return None
    if d_mem._uses_inherited_draft_cache(d_case.model):
        p_plans = tuple(draft_layer_plans(p_case.model, p_kind))
        d_plans = tuple(draft_layer_plans(d_case.model, d_kind))
        return _ActiveDraftHandoff(
            kind=d_kind, inherited=True, eff_tokens=eff_tokens,
            p_draft_spec=p_spec, d_draft_spec=d_spec,
            p_draft_plans=p_plans, d_draft_plans=d_plans,
        )
    from mindie_agent.sim.catalog.cache_draft import (
        _draft_is_dcp_sharded,
        _draft_row_bytes_int,
    )

    p_par, d_par = p_case.runtime.parallel, d_case.runtime.parallel
    p_block = max(1, int(p_case.runtime.kv_block_size or cp_interleave(Slot.of(p_case.runtime))))
    d_block = max(1, int(d_case.runtime.kv_block_size or cp_interleave(Slot.of(d_case.runtime))))
    p_row = int(_draft_row_bytes_int(p_case.model, p_spec, tp=p_par.tp))
    d_row = int(_draft_row_bytes_int(d_case.model, d_spec, tp=d_par.tp))
    p_shd = bool(_draft_is_dcp_sharded(
        p_case.model, p_par, p_kind,
        dcp=int(p_par.cp or 1), draft_page=p_block * p_row,
    ))
    d_shd = bool(_draft_is_dcp_sharded(
        d_case.model, d_par, d_kind,
        dcp=int(d_par.cp or 1), draft_page=d_block * d_row,
    ))
    return _ActiveDraftHandoff(
        kind=d_kind, inherited=False, eff_tokens=eff_tokens,
        p_draft_spec=p_spec, d_draft_spec=d_spec,
        p_draft_plans=(), d_draft_plans=(),
        p_row_bytes=p_row, d_row_bytes=d_row,
        p_sharded=p_shd, d_sharded=d_shd,
    )


def _handoff_rank_views(
    case: CaseSpec, layer: LayerPlan, parallel: ParallelSpec, ranks: Sequence[int], ledger: Memory,
    owners: _OwnerSpans | None, head_spans: Sequence[RowRange], has_head_axis: bool, tokens: int,
    *, stage: int = 0, replica: int = 0, phase: str = "prefill",
) -> list[_RankView]:
    eff_cp = layer_dcp_degree(layer, parallel)
    if owners is not None:
        spans = tuple(_token_span(ledger, index, tokens) for index in range(len(ranks)))
        component_owners = owners
    else:
        spans = tuple(
            _head_token_span(
                index, tokens, head_spans if has_head_axis else (), eff_cp,
                total_ranks=len(ranks), parallel=parallel,
            )
            for index in range(len(ranks))
        )
        # Preserve exact DCP interleaved ownership in layer_cache_components
        # whenever caller did not supply explicit T05 owner spans.
        component_owners = None
    interleave = cp_interleave(Slot.of(case.runtime))
    dsa_non_dcp_idx = (
        owners is None
        and eff_cp > 1
        and parallel.cp_plan == "dsa_cp"
        and layer.owns_index_k
        and not dcp_indexer_sharded(case.model, Slot.of(case.runtime))
        and layer_dcp_factors(layer, parallel)[2] <= 1
    )
    result = []
    for index, rank in enumerate(ranks):
        if owners is not None:
            cache_rank = index
        elif dsa_non_dcp_idx:
            cache_rank = index % eff_cp
        else:
            cache_rank = canonical_physical_rank(
                index, parallel, stage=stage, replica=replica, cohort_size=len(ranks),
            )
        raw_components = layer_cache_components(
            case.model, layer, parallel, tokens, capacity_padded=False,
            interleave=interleave,
            rank=Slot.of(cache_rank), owner_spans=Slot.of(component_owners) if component_owners is not None else EMPTY_SLOT,
            runtime=Slot.of(case.runtime), query_tokens=Slot.of(1), phase=phase,
        )
        components = {
            name: exact_int_bytes(val, f"pd_component_bytes:{name}")
            for name, val in raw_components.items()
            if name not in TRANSIENT_STATE_COMPONENTS
        }
        result.append((index, rank, components, spans[index], cache_rank))
    return result


def _sparse_offload_params(decode_mem: Memory, tokens: int) -> tuple[bool, set[int], int]:
    declared = declared_field(decode_mem.case.runtime.metadata, "sparse_kv_offload")
    sparse = declared.value if declared.present else None
    if not isinstance(sparse, dict) or not sparse:
        return False, set(), 0
    options = sparse.get("options")
    if isinstance(options, dict) and options.get("keep_device_kv_cache"):
        return False, set(), 0
    offload_layers = {
        wire_integer(layer, "pd_offload_layer_invalid")
        for layer in wire_array(sparse.get("offload_layers", []), "pd_offload_layers_invalid")
    }
    use_copy_sfa = not isinstance(options, dict) or bool(options.get("use_fused_copy_sfa", True))
    topk_buffer = wire_integer(sparse.get("topk_buffer_size", 0), "pd_offload_topk_buffer_invalid")
    hot_tokens = min(int(tokens), topk_buffer) if use_copy_sfa and topk_buffer > 0 else 0
    return True, offload_layers, hot_tokens


def compute_expected_pd_handoff_demand(
    prefill_case: CaseSpec,
    decode_case: CaseSpec,
    prefill_memory: Memory,
    decode_memory: Memory,
    tokens: int,
) -> PdExpectedDemand:
    """Authoritative exact integer demand shared by ``compute_pd_handoff_plan`` and ``serving.py``."""
    n_tokens = max(0, int(tokens))
    d_par = decode_case.runtime.parallel
    pp = max(1, int(d_par.pp))
    if n_tokens <= 0:
        return PdExpectedDemand(0, 0, 0, 0, 0, tuple(0.0 for _ in range(pp)), None)
    d_topo = _CohortStageTopology(d_par, machine=decode_case.machine, rank_offset=0)
    offload, offload_layers, hot_tokens = _sparse_offload_params(decode_memory, n_tokens)
    target_owners = decode_memory.rank_token_owners
    stage_hbm_total = [0] * pp
    stage_rank_hbm = [[0] * len(d_topo.ranks(0, st)) for st in range(pp)]
    host_total = 0
    draft_kv_total = 0
    draft_state_total = 0

    for layer in decode_case.model.layer_plans:
        st = int(decode_memory.layer_stage[layer.index])
        dst_ranks = d_topo.ranks(0, st)
        num_heads = int(layer.num_kv_heads or 0)
        has_head_axis = layer.attention in {"gqa", "projection_only"}
        target_spans = _local_head_spans(num_heads, d_par.tp) if has_head_axis else ()
        dst_views = _handoff_rank_views(
            decode_case, layer, d_par, dst_ranks, decode_memory,
            target_owners, target_spans, has_head_axis, n_tokens,
            stage=st, replica=0, phase="decode",
        )
        window = int(layer.window or 0)
        host_counted = False
        for index, _rank, values, span, cache_rank in dst_views:
            for comp, comp_bytes in values.items():
                if comp_bytes <= 0:
                    continue
                if offload and comp == "mla_kv" and layer.index in offload_layers:
                    win_start = max(0, n_tokens - window) if window > 0 else 0
                    runs = owned_runs(
                        comp, layer, decode_case.model, d_par, cache_rank, span,
                        n_tokens, win_start, runtime=decode_case.runtime,
                        explicit_span=(target_owners is not None),
                    )
                    owned_rows = sum(hi - lo for lo, hi in runs)
                    if owned_rows > 0:
                        if comp_bytes % owned_rows != 0:
                            raise ModelingError(
                                f"pd_handoff_offload_non_integer_row_bytes:{comp_bytes}:{owned_rows}"
                            )
                        row_unit = comp_bytes // owned_rows
                        if not host_counted:
                            host_total += (n_tokens - win_start) * row_unit
                            host_counted = True
                        hot_rows = sum(
                            hi - max(lo, n_tokens - hot_tokens)
                            for lo, hi in runs if hi > max(lo, n_tokens - hot_tokens)
                        )
                        hot_bytes = hot_rows * row_unit
                        stage_hbm_total[st] += hot_bytes
                        stage_rank_hbm[st][index] += hot_bytes
                else:
                    stage_hbm_total[st] += comp_bytes
                    stage_rank_hbm[st][index] += comp_bytes

    active_draft = _resolve_active_draft_handoff(
        prefill_case, decode_case, prefill_memory, decode_memory, n_tokens,
    )
    if active_draft is not None:
        draft_st = pp - 1
        dst_ranks = d_topo.ranks(0, draft_st)
        if active_draft.inherited:
            from mindie_agent.sim.catalog.cache_ownership import _draft_cache_parallel

            d_interleave = max(1, int(cp_interleave(Slot.of(decode_case.runtime))))
            d_draft_par = _draft_cache_parallel(
                decode_case.model, d_par, active_draft.kind,
                interleave=d_interleave,
                block_size=max(1, int(decode_case.runtime.kv_block_size or d_interleave)),
            )
            for d_layer in active_draft.d_draft_plans:
                num_heads = int(d_layer.num_kv_heads or 0)
                has_head_axis = d_layer.attention in {"gqa", "projection_only"}
                target_spans = _local_head_spans(num_heads, d_draft_par.tp) if has_head_axis else ()
                dst_views = _handoff_rank_views(
                    decode_case, d_layer, d_draft_par, dst_ranks, decode_memory,
                    target_owners, target_spans, has_head_axis, active_draft.eff_tokens,
                    stage=draft_st, replica=0, phase="decode",
                )
                for index, _rank, values, _span, _cache_rank in dst_views:
                    for comp, comp_bytes in values.items():
                        if comp_bytes <= 0:
                            continue
                        stage_hbm_total[draft_st] += comp_bytes
                        stage_rank_hbm[draft_st][index] += comp_bytes
                        if comp in SHARDED_STATE_COMPONENTS:
                            draft_state_total += comp_bytes
                        else:
                            draft_kv_total += comp_bytes
        else:
            d_cp = int(d_par.cp) if active_draft.d_sharded else 1
            for index in range(len(dst_ranks)):
                runs = _draft_token_runs(
                    decode_case, d_par, decode_memory, index, active_draft.eff_tokens,
                    d_cp, stage=draft_st, replica=0, cohort_size=len(dst_ranks),
                )
                owned_rows = sum(hi - lo for lo, hi in runs)
                layer_bytes = owned_rows * active_draft.d_row_bytes
                total_rank_draft = layer_bytes * int(active_draft.d_draft_spec.layers)
                stage_hbm_total[draft_st] += total_rank_draft
                stage_rank_hbm[draft_st][index] += total_rank_draft
                draft_kv_total += total_rank_draft

    hbm_total = sum(stage_hbm_total)
    decode_local = tuple(float(max(rank_bytes, default=0)) for rank_bytes in stage_rank_hbm)
    dcp_dp = max(1, d_topo._dcp_dp)
    local_w = max(1, d_topo._local_width)
    decode_cohort_stage_bytes = tuple(
        tuple(
            float(max(
                stage_rank_hbm[st][dp_off * local_w:(dp_off + 1) * local_w],
                default=0,
            ))
            for st in range(pp)
        )
        for dp_off in range(dcp_dp)
    )
    return PdExpectedDemand(
        total_volume_bytes=hbm_total + host_total,
        hbm_volume_bytes=hbm_total,
        host_volume_bytes=host_total,
        draft_kv_bytes=draft_kv_total,
        draft_state_bytes=draft_state_total,
        decode_local_stage_bytes=decode_local,
        active_draft=active_draft,
        decode_cohort_stage_bytes=decode_cohort_stage_bytes,
    )


def _conv_projection_byte_widths(layer: LayerPlan, row_bytes: int, tp_ratio: int) -> tuple[int, ...]:
    """Projection byte widths inside one conv-state row (``base_worker.py:197-260``)."""
    attn = str(layer.attention or "").strip().lower()
    if attn == "kda" and row_bytes % _CONV_PROJECTION_COUNT == 0:
        third = row_bytes // _CONV_PROJECTION_COUNT
        if third % tp_ratio == 0:
            return (third, third, third)
    if attn == "gdn":
        conv_k = max(2, int(layer.conv_kernel or 2))
        conv_rows = conv_k - 1
        conv_elems = int(layer.conv_state_elements or 0)
        row_elems = conv_elems // conv_rows if conv_rows > 0 and conv_elems > 0 else 0
        state_elems = int(layer.num_heads or 0) * int(layer.head_dim or 0)
        if row_elems > 0 and 0 < state_elems < row_elems and (row_elems - state_elems) % 2 == 0:
            q_elems = (row_elems - state_elems) // 2
            if row_bytes % row_elems == 0:
                elem_b = row_bytes // row_elems
                q_b = q_elems * elem_b
                v_b = state_elems * elem_b
                if q_b % tp_ratio == 0 and v_b % tp_ratio == 0:
                    return (q_b, q_b, v_b)
    return (row_bytes,)


def _emit_conv_displaced_slices(
    emit: _TransferEmitter, *, src_rank: int, dst_rank: int, component: str,
    source_stage: int, destination_stage: int, logical_layer: int, num_heads: int,
    src_tokens: tuple[int, int], dst_tokens: tuple[int, int],
    src_storage: str, dst_storage: str, src_size: int, dst_size: int,
    layer: LayerPlan, tp_ratio: int, rank_offset: int, src_is_wider: bool,
) -> None:
    """Emit exact 2D conv-state per-row, per-projection displaced integer byte slices."""
    conv_rows = max(1, int(layer.conv_kernel or 1) - 1)
    if src_size % conv_rows != 0 or dst_size % conv_rows != 0:
        slice_len = dst_size if src_is_wider else src_size
        emit(
            src_rank, dst_rank, component, slice_len,
            source_stage=source_stage, destination_stage=destination_stage,
            layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
            source_tokens=src_tokens, destination_tokens=dst_tokens,
            source_storage=src_storage, destination_storage=dst_storage,
            source_size=src_size,
            source_displacement=(rank_offset * slice_len if src_is_wider else 0),
            destination_size=dst_size,
            destination_displacement=(0 if src_is_wider else rank_offset * slice_len),
        )
        return
    wide_row = (src_size if src_is_wider else dst_size) // conv_rows
    narrow_row = (dst_size if src_is_wider else src_size) // conv_rows
    proj_widths = _conv_projection_byte_widths(layer, wide_row, tp_ratio)
    for row_idx in range(conv_rows):
        wide_row_base = row_idx * wide_row
        narrow_row_base = row_idx * narrow_row
        wide_off = 0
        narrow_off = 0
        for p_wide in proj_widths:
            p_narrow = p_wide // tp_ratio
            wide_disp = wide_row_base + wide_off + rank_offset * p_narrow
            narrow_disp = narrow_row_base + narrow_off
            emit(
                src_rank, dst_rank, component, p_narrow,
                source_stage=source_stage, destination_stage=destination_stage,
                layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                source_tokens=src_tokens, destination_tokens=dst_tokens,
                source_storage=src_storage, destination_storage=dst_storage,
                source_size=src_size,
                source_displacement=(wide_disp if src_is_wider else narrow_disp),
                destination_size=dst_size,
                destination_displacement=(narrow_disp if src_is_wider else wide_disp),
            )
            wide_off += p_wide
            narrow_off += p_narrow


def _emit_state_transfers(
    emit: _TransferEmitter, request: str, emitted_component: str, raw_component: str,
    layer: LayerPlan, logical_layer: int, source_stage: int, destination_stage: int,
    prefill_rep: int, decode_rep: int, src_views: Sequence[_RankView], dst_views: Sequence[_RankView],
    prefill_p: ParallelSpec, decode_p: ParallelSpec, num_heads: int,
) -> None:
    """Exact Mamba/KDA/GDN TP-sharded state slicing (zero rank-0 hotspot & exact offsets)."""
    is_sharded = raw_component in SHARDED_STATE_COMPONENTS
    attn = str(layer.attention or "").strip().lower()
    if not is_sharded:
        for dest_index, dest_rank, dest_values, dest_tokens, _ in dst_views:
            need = dest_values.get(raw_component, 0)
            if need <= 0:
                continue
            src_index, src_rank, src_values, src_tokens, _ = src_views[dest_index % len(src_views)]
            avail = src_values.get(raw_component, 0)
            if avail != need:
                raise ModelingError(
                    f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{emitted_component}:src={avail}:dst={need}"
                )
            emit(
                src_rank, dest_rank, emitted_component, need,
                source_stage=source_stage, destination_stage=destination_stage,
                layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                source_tokens=src_tokens, destination_tokens=dest_tokens,
                source_storage=f"pd:kv:{request}:prefill:r{prefill_rep}:rank{src_rank}",
                destination_storage=f"pd:kv:{request}:decode:r{decode_rep}:rank{dest_rank}",
                source_size=avail, source_displacement=0,
                destination_size=need, destination_displacement=0,
            )
        return

    kda_sharded_pcp = attn == "kda"
    s_p = int(prefill_p.tp) * (int(prefill_p.pcp) if kda_sharded_pcp else 1)
    s_d = int(decode_p.tp) * (int(decode_p.pcp) if kda_sharded_pcp else 1)
    if max(s_p, s_d) % min(s_p, s_d) != 0:
        raise ModelingError(f"pd_mamba_tp_ratio_non_integer:src={s_p},dst={s_d}")
    tp_ratio = max(s_p, s_d) // min(s_p, s_d)

    def _shard_and_plane(idx: int, par: ParallelSpec) -> tuple[int, int]:
        tp_n = max(1, int(par.tp))
        pcp_n = max(1, int(par.pcp))
        tp_i = idx % tp_n
        pcp_i = (idx // tp_n) % pcp_n
        dp_i = idx // (tp_n * pcp_n)
        if kda_sharded_pcp:
            return tp_i * pcp_n + pcp_i, dp_i
        return tp_i, dp_i * pcp_n + pcp_i

    src_by_shard: dict[int, list[tuple[int, int, int, tuple[int, int]]]] = defaultdict(list)
    for src_index, src_rank, src_values, src_tokens, _ in src_views:
        avail = src_values.get(raw_component, 0)
        if avail > 0:
            j_p, p_plane = _shard_and_plane(src_index, prefill_p)
            src_by_shard[j_p].append((p_plane, src_rank, avail, src_tokens))

    for dest_index, dest_rank, dest_values, dest_tokens, _ in dst_views:
        need = dest_values.get(raw_component, 0)
        if need <= 0:
            continue
        j_d, d_plane = _shard_and_plane(dest_index, decode_p)
        dst_storage = f"pd:kv:{request}:decode:r{decode_rep}:rank{dest_rank}"
        if s_p <= s_d:
            # 1 producer feeds tp_ratio receivers (s_p == s_d => tp_ratio == 1, rank_offset == 0).
            j_p = j_d // tp_ratio
            rank_offset = j_d % tp_ratio
            cands = src_by_shard.get(j_p)
            if not cands:
                raise ModelingError(
                    f"pd_handoff_component_range_uncovered:{request}:{logical_layer}:{emitted_component}"
                )
            _, src_rank, avail, src_tokens = cands[d_plane % len(cands)]
            if avail != need * tp_ratio:
                raise ModelingError(
                    f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{emitted_component}:src={avail}:dst={need}"
                )
            src_storage = f"pd:kv:{request}:prefill:r{prefill_rep}:rank{src_rank}"
            if tp_ratio == 1:
                emit(
                    src_rank, dest_rank, emitted_component, need,
                    source_stage=source_stage, destination_stage=destination_stage,
                    layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                    source_tokens=src_tokens, destination_tokens=dest_tokens,
                    source_storage=src_storage, destination_storage=dst_storage,
                    source_size=avail, source_displacement=0,
                    destination_size=need, destination_displacement=0,
                )
            elif raw_component == "conv_state":
                _emit_conv_displaced_slices(
                    emit, src_rank=src_rank, dst_rank=dest_rank, component=emitted_component,
                    source_stage=source_stage, destination_stage=destination_stage,
                    logical_layer=logical_layer, num_heads=num_heads,
                    src_tokens=src_tokens, dst_tokens=dest_tokens,
                    src_storage=src_storage, dst_storage=dst_storage,
                    src_size=avail, dst_size=need, layer=layer,
                    tp_ratio=tp_ratio, rank_offset=rank_offset, src_is_wider=True,
                )
            else:
                emit(
                    src_rank, dest_rank, emitted_component, need,
                    source_stage=source_stage, destination_stage=destination_stage,
                    layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                    source_tokens=src_tokens, destination_tokens=dest_tokens,
                    source_storage=src_storage, destination_storage=dst_storage,
                    source_size=avail, source_displacement=rank_offset * need,
                    destination_size=need, destination_displacement=0,
                )
        else:
            # tp_ratio producers merge into 1 receiver.
            for rank_offset in range(tp_ratio):
                j_p = j_d * tp_ratio + rank_offset
                cands = src_by_shard.get(j_p)
                if not cands:
                    raise ModelingError(
                        f"pd_handoff_component_range_uncovered:{request}:{logical_layer}:{emitted_component}"
                    )
                _, src_rank, avail, src_tokens = cands[d_plane % len(cands)]
                if need != avail * tp_ratio:
                    raise ModelingError(
                        f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{emitted_component}:src={avail}:dst={need}"
                    )
                src_storage = f"pd:kv:{request}:prefill:r{prefill_rep}:rank{src_rank}"
                if raw_component == "conv_state":
                    _emit_conv_displaced_slices(
                        emit, src_rank=src_rank, dst_rank=dest_rank, component=emitted_component,
                        source_stage=source_stage, destination_stage=destination_stage,
                        logical_layer=logical_layer, num_heads=num_heads,
                        src_tokens=src_tokens, dst_tokens=dest_tokens,
                        src_storage=src_storage, dst_storage=dst_storage,
                        src_size=avail, dst_size=need, layer=layer,
                        tp_ratio=tp_ratio, rank_offset=rank_offset, src_is_wider=False,
                    )
                else:
                    emit(
                        src_rank, dest_rank, emitted_component, avail,
                        source_stage=source_stage, destination_stage=destination_stage,
                        layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                        source_tokens=src_tokens, destination_tokens=dest_tokens,
                        source_storage=src_storage, destination_storage=dst_storage,
                        source_size=avail, source_displacement=0,
                        destination_size=need, destination_displacement=rank_offset * avail,
                    )


def _gqa_kv_plane_weights(model: ModelSpec | None, layer: LayerPlan, *, phase: str = "decode") -> tuple[int, int]:
    """Return exact positive integer ``(k_bytes, v_bytes)`` weights per head-token."""
    if model is None:
        return 1, 1
    k_fmt, v_fmt, is_shared = gqa_kv_formats(model, plan=Slot.of(layer), phase=phase)
    k_dim = max(1, int(layer.head_dim or model.head_dim or 1))
    v_dim = max(1, int(layer.v_head_dim or k_dim))
    if is_shared and k_dim == v_dim:
        return 1, 1
    k_b = max(1, int(k_fmt.row_bytes(k_dim)))
    v_b = max(1, int(v_fmt.row_bytes(v_dim)))
    return k_b, v_b


def _assert_matching_cache_abi(
    prefill_case: CaseSpec, decode_case: CaseSpec, layer: LayerPlan, raw_component: str,
    request: str, logical_layer: int,
) -> None:
    """Fail closed when prefill and decode declare incompatible cache wire formats."""
    if (raw_component in {"gqa_kv", "index_k"}
            and gbsa_cache_layout(prefill_case.runtime) != gbsa_cache_layout(decode_case.runtime)):
        raise ModelingError(
            f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{raw_component}"
        )
    if raw_component == "gqa_kv":
        p_fmt = gqa_kv_formats(prefill_case.model, plan=Slot.of(layer), phase="prefill")
        d_fmt = gqa_kv_formats(decode_case.model, plan=Slot.of(layer), phase="decode")
        if p_fmt != d_fmt:
            raise ModelingError(
                f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{raw_component}"
            )
        return
    if raw_component == "index_k":
        p_index = _resolve_index_cache_format(prefill_case.model, layer, phase="prefill")
        d_index = _resolve_index_cache_format(decode_case.model, layer, phase="decode")
        if p_index != d_index:
            raise ModelingError(
                f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{raw_component}"
            )
        return
    if raw_component in ROW_COMPONENTS:
        p_cache = cache_format(prefill_case.model, raw_component, plan=Slot.of(layer), phase="prefill")
        d_cache = cache_format(decode_case.model, raw_component, plan=Slot.of(layer), phase="decode")
        if p_cache != d_cache:
            raise ModelingError(
                f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{raw_component}"
            )


def _consecutive_int_runs(values: Iterable[int]) -> list[list[int]]:
    ordered = sorted(int(v) for v in values)
    if not ordered:
        return []
    runs: list[list[int]] = [[ordered[0]]]
    for val in ordered[1:]:
        if val == runs[-1][-1] + 1:
            runs[-1].append(val)
        else:
            runs.append([val])
    return runs


def _packed_run_offsets(runs: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    prefix = 0
    offsets: list[int] = []
    for lo, hi in runs:
        offsets.append(prefix)
        prefix += hi - lo
    return tuple(offsets)


def _intersect_head_runs(
    src_runs: tuple[tuple[int, int], ...],
    src_offsets: tuple[int, ...],
    dst_runs: tuple[tuple[int, int], ...],
    dst_offsets: tuple[int, ...],
) -> Iterator[tuple[int, int, int, int, int, int]]:
    source = iter(zip(src_runs, src_offsets, strict=True))
    destination = iter(zip(dst_runs, dst_offsets, strict=True))
    src, dst = next(source, None), next(destination, None)
    while src is not None and dst is not None:
        (s_lo, s_hi), s_prefix = src
        (d_lo, d_hi), d_prefix = dst
        lo, hi = max(s_lo, d_lo), min(s_hi, d_hi)
        if hi > lo:
            yield s_lo, s_prefix, d_lo, d_prefix, lo, hi
        if s_hi <= d_hi:
            src = next(source, None)
        if d_hi <= s_hi:
            dst = next(destination, None)


def _emit_head_piece_groups(
    emit: _TransferEmitter, request: str, emitted_component: str, logical_layer: int,
    source_stage: int, destination_stage: int, src_rank: int, dest_rank: int,
    src_storage: str, dst_storage: str, sspan: RowRange, dspan: RowRange,
    src_comp_bytes: int, need: int, per_head_token: int, s_lo: int, s_prefix: int,
    d_lo: int, d_prefix: int, grouped: Mapping[RowRange, list[int]], split_kv: bool,
    model: ModelSpec | None, layer: LayerPlan | None,
) -> None:
    plane_specs: tuple[tuple[str, int], ...]
    if split_kv:
        if model is None or layer is None:
            raise ModelingError("pd_split_kv_requires_cache_geometry")
        k_w, v_w = _gqa_kv_plane_weights(model, layer, phase="decode")
        tot_w = k_w + v_w
        plane_specs = (("gqa_k", k_w), ("gqa_v", v_w))
        for total_val in (per_head_token, src_comp_bytes, need):
            if (total_val * k_w) % tot_w != 0 or (total_val * v_w) % tot_w != 0:
                raise ModelingError(f"pd_transfer_split_kv_non_integer:{request}:{logical_layer}")
    else:
        tot_w = 1
        plane_specs = ((emitted_component, 1),)
    src_heads = sspan[1] - sspan[0]
    dst_heads = dspan[1] - dspan[0]
    for (piece_lo, piece_hi), heads in grouped.items():
        for group in _consecutive_int_runs(heads):
            head_slice = (group[0], group[-1] + 1)
            src_off = (s_prefix + piece_lo - s_lo) * src_heads + group[0] - sspan[0]
            dst_off = (d_prefix + piece_lo - d_lo) * dst_heads + group[0] - dspan[0]
            for plane, plane_w in plane_specs:
                unit = (per_head_token * plane_w) // tot_w
                rows = piece_hi - piece_lo
                row_bytes = unit * len(group)
                emit(
                    src_rank, dest_rank, plane, row_bytes * rows,
                    source_stage=source_stage, destination_stage=destination_stage,
                    layer=logical_layer, source_span=head_slice, destination_span=head_slice,
                    source_tokens=(piece_lo, piece_hi), destination_tokens=(piece_lo, piece_hi),
                    source_storage=src_storage, destination_storage=dst_storage,
                    source_size=(src_comp_bytes * plane_w) // tot_w,
                    source_displacement=unit * src_off,
                    destination_size=(need * plane_w) // tot_w,
                    destination_displacement=unit * dst_off,
                    row_count=rows, source_stride_bytes=unit * src_heads,
                    destination_stride_bytes=unit * dst_heads,
                )


def _emit_head_transfers(
    emit: _TransferEmitter, request: str, emitted_component: str, raw_component: str,
    layer: LayerPlan, logical_layer: int, source_stage: int, destination_stage: int,
    prefill_rep: int, decode_rep: int, src_views: Sequence[_RankView], dst_views: Sequence[_RankView],
    source_spans: Sequence[RowRange], target_spans: Sequence[RowRange],
    prefill_case: CaseSpec, decode_case: CaseSpec, prefill_p: ParallelSpec, decode_p: ParallelSpec,
    window_start: int, tokens: int, split_kv: bool, *,
    source_owners: _OwnerSpans | None = None, target_owners: _OwnerSpans | None = None,
) -> None:
    """Upstream ``push_worker.py:482-505`` GQA head transfer with exact interleaved DCP runs."""
    _assert_matching_cache_abi(prefill_case, decode_case, layer, raw_component, request, logical_layer)
    tp_p = max(1, int(prefill_p.tp))
    pcp_p = max(1, int(prefill_p.pcp))
    tp_d = max(1, int(decode_p.tp))
    pcp_d = max(1, int(decode_p.pcp))
    distinct_p = len(set(source_spans)) if source_spans else 1
    replicas_p = max(1, tp_p // max(1, distinct_p))
    p_dcp = layer_dcp_degree(layer, prefill_p)
    d_dcp = layer_dcp_degree(layer, decode_p)

    def _build_manifest(case: CaseSpec, parallel: ParallelSpec, views: Sequence[_RankView], *, explicit_span: bool) -> list[_HeadManifest]:
        out = []
        for idx, rank, values, span, cache_rank in views:
            runs = owned_runs(
                raw_component, layer, case.model, parallel, cache_rank, span,
                tokens, window_start, runtime=case.runtime, explicit_span=explicit_span,
            )
            out.append((idx, rank, values, runs, _packed_run_offsets(runs), sum(hi - lo for lo, hi in runs)))
        return out

    src_manifest = _build_manifest(prefill_case, prefill_p, src_views, explicit_span=(source_owners is not None))
    dst_manifest = _build_manifest(decode_case, decode_p, dst_views, explicit_span=(target_owners is not None))

    for dest_index, dest_rank, dest_values, dst_runs, dst_offsets, dst_rows in dst_manifest:
        need = dest_values.get(raw_component, 0)
        dspan = target_spans[dest_index % max(1, len(target_spans))]
        if need <= 0 or dspan[1] <= dspan[0] or dst_rows <= 0:
            continue
        denom = (dspan[1] - dspan[0]) * dst_rows
        if need % denom != 0:
            raise ModelingError(
                f"pd_transfer_non_integer_head_bytes:{request}:{logical_layer}:{need}:{denom}"
            )
        per_head_token = need // denom
        d_tp = dest_index % tp_d
        d_pcp = (dest_index // tp_d) % pcp_d
        if p_dcp == 1 and d_dcp == 1 and source_owners is None:
            ordered_sources = [
                entry for entry in src_manifest
                if ((entry[0] // tp_p) % pcp_p) == (d_pcp % pcp_p)
                and (entry[0] % tp_p) % replicas_p == (d_tp % replicas_p)
            ]
        else:
            shift = dest_index % max(1, len(src_manifest))
            ordered_sources = list(src_manifest[shift:]) + list(src_manifest[:shift])

        covered: dict[int, list[tuple[int, int]]] = {}
        dst_storage = f"pd:kv:{request}:decode:r{decode_rep}:rank{dest_rank}"
        for src_index, src_rank, src_values, src_runs, src_offsets, src_rows in ordered_sources:
            sspan = source_spans[src_index % max(1, len(source_spans))]
            common = [h for h in range(dspan[0], dspan[1]) if sspan[0] <= h < sspan[1]]
            src_comp_bytes = src_values.get(raw_component, 0)
            if not common or src_comp_bytes <= 0 or src_rows <= 0:
                continue
            src_denom = (sspan[1] - sspan[0]) * src_rows
            if src_comp_bytes % src_denom != 0 or (src_comp_bytes // src_denom) != per_head_token:
                raise ModelingError(
                    f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{raw_component}"
                )
            src_storage = f"pd:kv:{request}:prefill:r{prefill_rep}:rank{src_rank}"
            source_coverage: defaultdict[int, list[RowRange]] = defaultdict(list)
            for s_lo, s_prefix, d_lo, d_prefix, lo, hi in _intersect_head_runs(
                src_runs, src_offsets, dst_runs, dst_offsets,
            ):
                grouped: dict[tuple[int, int], list[int]] = {}
                for head in common:
                    for piece_lo, piece_hi in _uncovered_intervals(covered.get(head, []), lo, hi):
                        grouped.setdefault((piece_lo, piece_hi), []).append(head)
                        source_coverage[head].append((piece_lo, piece_hi))
                if grouped:
                    _emit_head_piece_groups(
                        emit, request, emitted_component, logical_layer,
                        source_stage, destination_stage, src_rank, dest_rank,
                        src_storage, dst_storage, sspan, dspan,
                        src_comp_bytes, need, per_head_token,
                        s_lo, s_prefix, d_lo, d_prefix, grouped,
                        split_kv, decode_case.model, layer,
                    )
            for head, pieces in source_coverage.items():
                covered[head] = sorted((*covered.get(head, []), *pieces))
        missing = [
            h for h in range(dspan[0], dspan[1])
            if sum(p_hi - p_lo for p_lo, p_hi in covered.get(h, [])) < dst_rows
        ]
        if missing:
            raise ModelingError(
                f"pd_handoff_source_head_uncovered:{request}:{logical_layer}:{dest_rank}:{missing}"
            )


def _emit_row_transfers(
    emit: _TransferEmitter, request: str, emitted_component: str, raw_component: str,
    layer: LayerPlan, logical_layer: int, source_stage: int, destination_stage: int,
    prefill_rep: int, decode_rep: int, src_views: Sequence[_RankView], dst_views: Sequence[_RankView],
    prefill_case: CaseSpec, decode_case: CaseSpec, prefill_p: ParallelSpec, decode_p: ParallelSpec,
    tokens: int, window_start: int, num_heads: int, offload: bool, offload_layers: set[int],
    hot_tokens: int, destination: Sequence[int], *, source_owners: _OwnerSpans | None = None,
    target_owners: _OwnerSpans | None = None,
) -> None:
    """Upstream ``push_worker.py:470-481`` DCP-group-filtered MLA/index row transfer."""
    _assert_matching_cache_abi(prefill_case, decode_case, layer, raw_component, request, logical_layer)

    def manifest(case: CaseSpec, parallel: ParallelSpec, entries: Sequence[_RankView], *, explicit_span: bool) -> list[_RowManifest]:
        return [
            (
                index,
                rank,
                owned_runs(
                    raw_component, layer, case.model, parallel, cache_rank, span,
                    tokens, window_start, runtime=case.runtime,
                    explicit_span=explicit_span,
                ),
                values.get(raw_component, 0),
            )
            for index, rank, values, span, cache_rank in entries
        ]

    src_manifest = manifest(prefill_case, prefill_p, src_views, explicit_span=(source_owners is not None))
    dst_manifest = manifest(decode_case, decode_p, dst_views, explicit_span=(target_owners is not None))
    all_sources = [(rank, runs, size) for _idx, rank, runs, size in src_manifest]

    # Upstream push_worker.py:478-481 replica group partitioning (zero 8x rank-0 hotspot).
    if raw_component == "index_k":
        from mindie_agent.sim.catalog.context_parallel import dcp_indexer_sharded

        eff_p_dcp = (
            layer_dcp_degree(layer, prefill_p)
            if (dcp_indexer_sharded(prefill_case.model, Slot.of(prefill_case.runtime))
                or prefill_p.cp_plan == "dsa_cp")
            else 1
        )
    else:
        eff_p_dcp = layer_dcp_degree(layer, prefill_p)
    p_total = len(src_manifest)
    use_groups = (
        source_owners is None
        and eff_p_dcp >= 1
        and p_total >= eff_p_dcp
        and p_total % eff_p_dcp == 0
        and (p_total // eff_p_dcp) > 1
    )
    replicas = (p_total // eff_p_dcp) if use_groups else 1
    grouped_sources: dict[int, list[tuple[int, tuple[tuple[int, int], ...], int]]] = defaultdict(list)
    if use_groups:
        for src_idx, rank, runs, size in src_manifest:
            j_p = _upstream_rank_coord(src_idx, prefill_p)
            grouped_sources[j_p // eff_p_dcp].append((rank, runs, size))

    sparse_layer = offload and raw_component == "mla_kv" and logical_layer in offload_layers
    receivers: list[tuple[int, int, tuple[RowRange, ...], _TransferTier, str, int | None]] = []
    dst_row_unit: int | None = None
    for _dst_idx, _rank, runs, need in dst_manifest:
        n_rows = sum(hi - lo for lo, hi in runs)
        if need > 0 and n_rows > 0:
            if need % n_rows != 0:
                raise ModelingError(
                    f"pd_transfer_non_integer_row_bytes:need={need},rows={n_rows}"
                )
            dst_row_unit = need // n_rows
            break
    if sparse_layer:
        host_slot = logical_layer % len(destination)
        receivers.append((
            host_slot, destination[host_slot], ((window_start, tokens),),
            "host", f"pd:host:{request}:decode:r{decode_rep}", dst_row_unit,
        ))
    for dst_idx, rank, runs, need in dst_manifest:
        if need <= 0:
            continue
        full_rows = sum(hi - lo for lo, hi in runs)
        rank_unit = (need // full_rows) if full_rows > 0 else dst_row_unit
        if sparse_layer:
            runs = tuple(
                (max(lo, tokens - hot_tokens), hi)
                for lo, hi in runs if hi > max(lo, tokens - hot_tokens)
            )
            if not runs:
                continue
        storage = f"pd:kv:{request}:decode:r{decode_rep}:rank{rank}"
        receivers.append((dst_idx, rank, runs, "hbm", storage, rank_unit))

    ratio = (
        max(1, int(layer.compress_ratio or 1), int(layer.index_kpool or 1))
        if raw_component == "index_k"
        else max(1, int(layer.compress_ratio or 1))
        if raw_component == "compressed_kv"
        else 1
    )
    for dst_idx, dst_rank, runs, tier, storage, expected_unit in receivers:
        if use_groups:
            j_d = _upstream_rank_coord(dst_idx, decode_p) if tier == "hbm" else dst_idx
            cand_sources = grouped_sources.get(j_d % replicas) or all_sources
        else:
            cand_sources = all_sources
        target_rows = sum(hi - lo for lo, hi in runs)
        received = 0
        for src_rank, lo, hi, size, offset, unit in transfers_for_runs(cand_sources, runs):
            if expected_unit is not None and unit != expected_unit:
                raise ModelingError(
                    f"pd_handoff_cache_abi_mismatch:{request}:{logical_layer}:{raw_component}:src={unit}:dst={expected_unit}"
                )
            token_span = (lo * ratio, hi * ratio)
            emit(
                src_rank, dst_rank, emitted_component, (hi - lo) * unit,
                source_stage=source_stage, destination_stage=destination_stage,
                layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                source_tokens=token_span, destination_tokens=token_span, tier=tier,
                source_storage=f"pd:kv:{request}:prefill:r{prefill_rep}:rank{src_rank}",
                destination_storage=storage, source_size=size, source_displacement=offset,
                destination_size=target_rows * unit, destination_displacement=received * unit,
                tokens_per_row=ratio,
            )
            received += hi - lo


def _cohort_stage_ranks(exec_obj: _StageExecution, parallel: ParallelSpec, replica: int, stage: int) -> tuple[int, ...]:
    """Return full DCP-DP cohort stage ranks for both ``_CohortStageTopology`` and live ``Topology``."""
    topo = exec_obj.topology
    if isinstance(topo, _CohortStageTopology):
        return tuple(topo.ranks(replica, stage))
    dcp_dp = max(1, int(parallel.dcp_dp_width or 1))
    if dcp_dp <= 1:
        return tuple(topo.ranks(replica, stage))
    first_rep = (int(replica) // dcp_dp) * dcp_dp
    out: list[int] = []
    for dp_off in range(dcp_dp):
        out.extend(topo.ranks(first_rep + dp_off, stage))
    return tuple(out)


def _cohort_rank_replicas(
    exec_obj: _StageExecution, parallel: ParallelSpec, replica: int, stage: int,
) -> dict[int, int]:
    """Map each physical rank in the DCP-DP stage cohort to its owning DP replica."""
    topo = exec_obj.topology
    dcp_dp = max(1, int(parallel.dcp_dp_width or 1))
    primary = int(replica)
    if dcp_dp <= 1:
        return {int(rk): primary for rk in topo.ranks(primary, stage)}
    first_rep = (primary // dcp_dp) * dcp_dp
    if isinstance(topo, _CohortStageTopology):
        all_ranks = tuple(topo.ranks(primary, stage))
        local_w = max(1, int(parallel.tp) * int(parallel.pcp))
        return {
            int(rk): first_rep + min(dcp_dp - 1, idx // local_w)
            for idx, rk in enumerate(all_ranks)
        }
    out: dict[int, int] = {}
    for dp_off in range(dcp_dp):
        rep_i = first_rep + dp_off
        for rk in topo.ranks(rep_i, stage):
            out[int(rk)] = rep_i
    return out


def _draft_token_runs(
    case: CaseSpec,
    parallel: ParallelSpec,
    memory: Memory,
    index: int,
    eff_tokens: int,
    cp: int,
    *,
    stage: int,
    replica: int,
    cohort_size: int,
) -> tuple[tuple[int, int], ...]:
    """Exact half-open interleaved token runs owned by one rank for non-inherited draft KV."""
    toks = max(0, int(eff_tokens))
    if toks <= 0:
        return ()
    cp_n = max(1, int(cp))
    if cp_n <= 1:
        return ((0, toks),)
    if memory.rank_token_owners is not None:
        lo, hi = _token_span(memory, index, toks)
        return ((lo, hi),) if hi > lo else ()
    block = max(1, int(cp_interleave(Slot.of(case.runtime))))
    cache_rank = canonical_physical_rank(
        index, parallel, stage=stage, replica=replica, cohort_size=cohort_size,
    )
    tp_dim = max(1, int(parallel.tp or 1))
    pcp_dim = max(1, int(parallel.pcp or 1))
    pp_dim = max(1, int(parallel.pp or 1))
    dp_dim = max(1, int(parallel.dp or 1))
    pcp_f = max(1, int(parallel.dcp_pcp_factor or 1))
    tp_g = max(1, int(parallel.dcp_tp_gather or 1))
    dp_w = max(1, int(parallel.dcp_dp_width or 1))
    tp_i = cache_rank % tp_dim
    pcp_i = (cache_rank // tp_dim) % pcp_dim
    dp_i = (cache_rank // (tp_dim * pcp_dim * pp_dim)) % dp_dim
    if dp_w > 1:
        cp_rank = ((dp_i % dp_w) * (pcp_f * tp_g) + (pcp_i % pcp_f) * tp_g + (tp_i % tp_g)) % cp_n
    else:
        cp_rank = ((tp_i % tp_g) * pcp_f + (pcp_i % pcp_f)) % cp_n
    return interleaved_token_runs(toks, cp_n, block, cp_rank)


def pd_destination_rank_offset(prefill_case: CaseSpec, decode_case: CaseSpec) -> int:
    """Canonical pool-level connector rank shift."""
    return disjoint_destination_rank_offset(
        tuple(die.rank for die in prefill_case.machine.dies),
        tuple(die.rank for die in decode_case.machine.dies),
    )


def _bind_layer_handoff(
    layer: LayerPlan, logical_layer: int, source_stage: int, destination_stage: int,
    request: str, tokens: int, published: PublishedRows | None, emit: _TransferEmitter,
    prefill_exec: _StageExecution, decode_exec: _StageExecution, prefill_rep: int, decode_rep: int,
    prefill_case: CaseSpec, decode_case: CaseSpec, prefill_p: ParallelSpec, decode_p: ParallelSpec,
    prefill_mem: Memory, decode_mem: Memory, offload: bool, offload_layers: set[int], hot_tokens: int,
    *, component_prefix: str = "",
) -> None:
    source = _cohort_stage_ranks(prefill_exec, prefill_p, prefill_rep, source_stage)
    destination = _cohort_stage_ranks(decode_exec, decode_p, decode_rep, destination_stage)
    if not source or not destination:
        raise ModelingError("pd_handoff_missing_stage_ranks:" + request)
    num_heads = int(layer.num_kv_heads or 0)
    has_head_axis = layer.attention in {"gqa", "projection_only"}
    source_spans = _local_head_spans(num_heads, prefill_p.tp) if has_head_axis else ()
    target_spans = _local_head_spans(num_heads, decode_p.tp) if has_head_axis else ()
    source_owners = prefill_mem.rank_token_owners
    target_owners = decode_mem.rank_token_owners

    src_views = _handoff_rank_views(
        prefill_case, layer, prefill_p, source, prefill_mem,
        source_owners, source_spans, has_head_axis, tokens,
        stage=source_stage, replica=prefill_rep, phase="prefill",
    )
    dst_views = _handoff_rank_views(
        decode_case, layer, decode_p, destination, decode_mem,
        target_owners, target_spans, has_head_axis, tokens,
        stage=destination_stage, replica=decode_rep, phase="decode",
    )
    components = {name for _, _, values, _, _ in src_views for name in values}
    components |= {name for _, _, values, _, _ in dst_views for name in values}
    gqa_components = {name for name in HEAD_COMPONENTS if has_head_axis and num_heads > 0}
    split_kv = (
        not component_prefix
        and num_heads > 0
        and _published_for(published, "prefill", request, logical_layer, "gqa_k") is not None
        and _published_for(published, "prefill", request, logical_layer, "gqa_v") is not None
    )
    for raw_component in sorted(components):
        emitted_component = f"{component_prefix}{raw_component}"
        window = int(layer.window or 0)
        windowed = raw_component == "window" or (
            raw_component in {"gqa_kv", "mla_kv"} and window > 0
        )
        window_start = max(0, tokens - window) if windowed else 0
        if raw_component in gqa_components:
            _emit_head_transfers(
                emit, request, emitted_component, raw_component, layer, logical_layer,
                source_stage, destination_stage, prefill_rep, decode_rep,
                src_views, dst_views, source_spans, target_spans,
                prefill_case, decode_case, prefill_p, decode_p,
                window_start, tokens, split_kv,
                source_owners=source_owners, target_owners=target_owners,
            )
            continue
        if raw_component in ROW_COMPONENTS:
            _emit_row_transfers(
                emit, request, emitted_component, raw_component, layer, logical_layer,
                source_stage, destination_stage, prefill_rep, decode_rep,
                src_views, dst_views, prefill_case, decode_case, prefill_p, decode_p,
                tokens, window_start, num_heads, offload, offload_layers, hot_tokens,
                destination, source_owners=source_owners, target_owners=target_owners,
            )
            continue
        _emit_state_transfers(
            emit, request, emitted_component, raw_component, layer, logical_layer,
            source_stage, destination_stage, prefill_rep, decode_rep,
            src_views, dst_views, prefill_p, decode_p, num_heads,
        )


def _emit_non_inherited_gqa_draft_handoff(
    draft_info: _ActiveDraftHandoff,
    *,
    body_layers: int,
    request: str,
    emit: _TransferEmitter,
    source_stage: int,
    destination_stage: int,
    source: tuple[int, ...],
    destination: tuple[int, ...],
    prefill_rep: int,
    decode_rep: int,
    prefill_case: CaseSpec,
    decode_case: CaseSpec,
    prefill_mem: Memory,
    decode_mem: Memory,
    prefill_p: ParallelSpec,
    decode_p: ParallelSpec,
    num_heads: int,
    p_cp: int,
    d_cp: int,
    comp: str,
) -> None:
    """Emit exact integer head+token intersected ``PDTransfer`` records for GQA draft caches."""
    src_head_spans = _local_head_spans(num_heads, prefill_p.tp)
    dst_head_spans = _local_head_spans(num_heads, decode_p.tp)
    p_local_h = src_head_spans[0][1] - src_head_spans[0][0]
    d_local_h = dst_head_spans[0][1] - dst_head_spans[0][0]
    if (
        p_local_h <= 0
        or d_local_h <= 0
        or draft_info.p_row_bytes % p_local_h != 0
        or draft_info.d_row_bytes % d_local_h != 0
    ):
        raise ModelingError(
            f"pd_draft_non_integer_head_bytes:{request}:{draft_info.p_row_bytes}:{draft_info.d_row_bytes}"
        )
    per_head_token = draft_info.d_row_bytes // d_local_h
    if draft_info.p_row_bytes // p_local_h != per_head_token:
        raise ModelingError(
            f"pd_draft_incompatible_head_bytes:{request}:{draft_info.p_row_bytes // p_local_h}:{per_head_token}"
        )
    toks = draft_info.eff_tokens
    tp_p, pcp_p = max(1, int(prefill_p.tp)), max(1, int(prefill_p.pcp))
    tp_d, pcp_d = max(1, int(decode_p.tp)), max(1, int(decode_p.pcp))
    replicas_p = max(1, tp_p // max(1, len(set(src_head_spans))))
    src_entries = []
    for s_idx, s_rank in enumerate(source):
        s_runs = _draft_token_runs(
            prefill_case, prefill_p, prefill_mem, s_idx, toks, p_cp,
            stage=source_stage, replica=prefill_rep, cohort_size=len(source),
        )
        src_entries.append((
            s_idx, s_rank, src_head_spans[s_idx % len(src_head_spans)],
            s_runs, _packed_run_offsets(s_runs), sum(hi - lo for lo, hi in s_runs),
        ))
    dst_entries = []
    for d_idx, d_rank in enumerate(destination):
        d_runs = _draft_token_runs(
            decode_case, decode_p, decode_mem, d_idx, toks, d_cp,
            stage=destination_stage, replica=decode_rep, cohort_size=len(destination),
        )
        dst_entries.append((
            d_idx, d_rank, dst_head_spans[d_idx % len(dst_head_spans)],
            d_runs, _packed_run_offsets(d_runs), sum(hi - lo for lo, hi in d_runs),
        ))
    source_owners = prefill_mem.rank_token_owners
    for layer_offset in range(int(draft_info.d_draft_spec.layers)):
        logical_layer = body_layers + layer_offset
        for d_idx, d_rank, dspan, d_runs, d_offsets, dst_rows in dst_entries:
            if dst_rows <= 0 or dspan[1] <= dspan[0]:
                continue
            dst_size = dst_rows * draft_info.d_row_bytes
            dst_storage = f"pd:kv:{request}:decode:r{decode_rep}:rank{d_rank}"
            if p_cp == 1 and d_cp == 1 and source_owners is None:
                d_tp, d_pcp = d_idx % tp_d, (d_idx // tp_d) % pcp_d
                ordered = [
                    entry for entry in src_entries
                    if ((entry[0] // tp_p) % pcp_p) == (d_pcp % pcp_p)
                    and (entry[0] % tp_p) % replicas_p == (d_tp % replicas_p)
                ]
            else:
                shift = d_idx % max(1, len(src_entries))
                ordered = src_entries[shift:] + src_entries[:shift]
            covered: dict[int, list[tuple[int, int]]] = {}
            for _s_idx, s_rank, sspan, s_runs, s_offsets, src_rows in ordered:
                common = [h for h in range(dspan[0], dspan[1]) if sspan[0] <= h < sspan[1]]
                if not common or src_rows <= 0:
                    continue
                src_size = src_rows * draft_info.p_row_bytes
                src_storage = f"pd:kv:{request}:prefill:r{prefill_rep}:rank{s_rank}"
                source_coverage: defaultdict[int, list[RowRange]] = defaultdict(list)
                for s_lo, s_prefix, d_lo, d_prefix, lo, hi in _intersect_head_runs(
                    s_runs, s_offsets, d_runs, d_offsets,
                ):
                    grouped: dict[tuple[int, int], list[int]] = {}
                    for head in common:
                        for piece_lo, piece_hi in _uncovered_intervals(covered.get(head, []), lo, hi):
                            grouped.setdefault((piece_lo, piece_hi), []).append(head)
                            source_coverage[head].append((piece_lo, piece_hi))
                    if grouped:
                        _emit_head_piece_groups(
                            emit, request, comp, logical_layer,
                            source_stage, destination_stage, s_rank, d_rank,
                            src_storage, dst_storage, sspan, dspan,
                            src_size, dst_size, per_head_token,
                            s_lo, s_prefix, d_lo, d_prefix, grouped,
                            False, None, None,
                        )
                for head, pieces in source_coverage.items():
                    covered[head] = sorted((*covered.get(head, []), *pieces))
            missing = [
                h for h in range(dspan[0], dspan[1])
                if sum(p_hi - p_lo for p_lo, p_hi in covered.get(h, [])) < dst_rows
            ]
            if missing:
                raise ModelingError(
                    f"pd_handoff_source_head_uncovered:{request}:{logical_layer}:{d_rank}:{missing}"
                )


def _bind_non_inherited_draft_handoff(
    draft_info: _ActiveDraftHandoff, body_layers: int, request: str, emit: _TransferEmitter,
    prefill_exec: _StageExecution, decode_exec: _StageExecution, prefill_rep: int, decode_rep: int,
    prefill_case: CaseSpec, decode_case: CaseSpec, prefill_mem: Memory, decode_mem: Memory,
    prefill_p: ParallelSpec, decode_p: ParallelSpec,
) -> None:
    """Emit explicit integer ``PDTransfer`` records for paired-SFA / non-inherited draft caches."""
    source_stage = max(0, int(prefill_p.pp) - 1)
    destination_stage = max(0, int(decode_p.pp) - 1)
    source = _cohort_stage_ranks(prefill_exec, prefill_p, prefill_rep, source_stage)
    destination = _cohort_stage_ranks(decode_exec, decode_p, decode_rep, destination_stage)
    if not source or not destination:
        raise ModelingError("pd_handoff_missing_stage_ranks:" + request)
    p_cp = int(prefill_p.cp) if draft_info.p_sharded else 1
    d_cp = int(decode_p.cp) if draft_info.d_sharded else 1
    comp = f"draft.{draft_info.d_draft_spec.attention_kind}_kv"
    num_heads = int(draft_info.d_draft_spec.num_kv_heads or 0)
    if str(draft_info.d_draft_spec.attention_kind) != "mla" and num_heads > 0:
        _emit_non_inherited_gqa_draft_handoff(
            draft_info, body_layers=body_layers, request=request, emit=emit,
            source_stage=source_stage, destination_stage=destination_stage,
            source=source, destination=destination,
            prefill_rep=prefill_rep, decode_rep=decode_rep,
            prefill_case=prefill_case, decode_case=decode_case,
            prefill_mem=prefill_mem, decode_mem=decode_mem,
            prefill_p=prefill_p, decode_p=decode_p,
            num_heads=num_heads, p_cp=p_cp, d_cp=d_cp, comp=comp,
        )
        return
    toks = draft_info.eff_tokens
    src_runs_all = []
    for s_idx, s_rank in enumerate(source):
        s_runs = _draft_token_runs(
            prefill_case, prefill_p, prefill_mem, s_idx, toks, p_cp,
            stage=source_stage, replica=prefill_rep, cohort_size=len(source),
        )
        src_runs_all.append((s_idx, s_rank, s_runs, sum(hi - lo for lo, hi in s_runs) * draft_info.p_row_bytes))

    complete_groups: list[list[tuple[int, tuple[tuple[int, int], ...], int]]] = []
    if prefill_mem.rank_token_owners is None and len(source) > max(1, p_cp):
        tp_dim = max(1, int(prefill_p.tp or 1))
        pcp_dim = max(1, int(prefill_p.pcp or 1))
        pp_dim = max(1, int(prefill_p.pp or 1))
        dp_dim = max(1, int(prefill_p.dp or 1))
        pcp_f = max(1, int(prefill_p.dcp_pcp_factor or 1)) if p_cp > 1 else 1
        tp_g = max(1, int(prefill_p.dcp_tp_gather or 1)) if p_cp > 1 else 1
        dp_w = max(1, int(prefill_p.dcp_dp_width or 1)) if p_cp > 1 else 1
        grouped_by_key: dict[
            tuple[int, int, int], list[tuple[int, tuple[tuple[int, int], ...], int]]
        ] = defaultdict(list)
        for s_idx, s_rank, runs, size in src_runs_all:
            cache_rank = canonical_physical_rank(
                s_idx, prefill_p, stage=source_stage, replica=prefill_rep, cohort_size=len(source),
            )
            tp_i = cache_rank % tp_dim
            pcp_i = (cache_rank // tp_dim) % pcp_dim
            dp_i = (cache_rank // (tp_dim * pcp_dim * pp_dim)) % dp_dim
            grouped_by_key[(dp_i // dp_w, pcp_i // pcp_f, tp_i // tp_g)].append((s_rank, runs, size))
        complete_groups = [
            members for members in grouped_by_key.values()
            if len(members) >= max(1, p_cp)
        ]
    flat_sources = [(s_rank, runs, size) for _idx, s_rank, runs, size in src_runs_all]

    for layer_offset in range(int(draft_info.d_draft_spec.layers)):
        logical_layer = body_layers + layer_offset
        for d_idx, d_rank in enumerate(destination):
            d_runs = _draft_token_runs(
                decode_case, decode_p, decode_mem, d_idx, toks, d_cp,
                stage=destination_stage, replica=decode_rep, cohort_size=len(destination),
            )
            target_rows = sum(hi - lo for lo, hi in d_runs)
            if target_rows <= 0:
                continue
            j_d = _upstream_rank_coord(d_idx, decode_p)
            cand_sources = (
                complete_groups[j_d % len(complete_groups)]
                if complete_groups else flat_sources
            )
            received = 0
            dst_storage = f"pd:kv:{request}:decode:r{decode_rep}:rank{d_rank}"
            for s_rank, lo, hi, size, offset, unit in transfers_for_runs(cand_sources, d_runs):
                emit(
                    s_rank, d_rank, comp, (hi - lo) * unit,
                    source_stage=source_stage, destination_stage=destination_stage,
                    layer=logical_layer, source_span=(0, num_heads), destination_span=(0, num_heads),
                    source_tokens=(lo, hi), destination_tokens=(lo, hi), tier="hbm",
                    source_storage=f"pd:kv:{request}:prefill:r{prefill_rep}:rank{s_rank}",
                    destination_storage=dst_storage, source_size=size, source_displacement=offset,
                    destination_size=target_rows * draft_info.d_row_bytes,
                    destination_displacement=received * draft_info.d_row_bytes,
                )
                received += hi - lo


def _verify_disjoint_integer_partition(
    request: str,
    transfers: list[PDTransfer],
    source_extents: Mapping[tuple[int, str, int], int],
    destination_extents: Mapping[tuple[int, str, int], int],
    expected_volume: int,
) -> None:
    """Verify exact 0-byte disjoint integer half-open ``[start, end)`` range conservation."""
    if not transfers:
        if expected_volume > 0:
            raise ModelingError(
                f"pd_handoff_empty_transfers_with_nonzero_demand:{request}:{expected_volume}"
            )
        return
    emitted_total = 0
    dst_intervals: dict[tuple[int, str, int], list[PDTransfer]] = defaultdict(list)
    for item in transfers:
        emitted_total += item.payload_bytes
        if not item.source_byte_range or not item.destination_byte_range:
            raise ModelingError(f"pd_handoff_missing_byte_range:{request}:{item.component}")
        s_lo, s_hi = item.source_byte_range
        s_key = (item.source_rank, item.source_storage, item.source_version)
        if s_lo < 0 or s_hi > source_extents.get(s_key, 0):
            raise ModelingError(f"pd_handoff_source_range_out_of_bounds:{request}:{s_key}")
        d_key = (item.destination_rank, item.destination_storage, item.destination_version)
        if item.destination_byte_range[1] > destination_extents.get(d_key, 0):
            raise ModelingError(f"pd_handoff_destination_range_out_of_bounds:{request}:{d_key}")
        dst_intervals[d_key].append(item)
    if emitted_total != expected_volume:
        raise ModelingError(
            f"pd_handoff_physical_range_not_conserved:{request}:{expected_volume}!={emitted_total}"
        )
    for d_key, items in dst_intervals.items():
        # Head rectangles are disjoint by the per-head token coverage sweep.
        # Their bounding byte intervals may overlap between head lanes.
        if any(item.destination_stride_bytes > item.row_bytes for item in items):
            if sum(item.payload_bytes for item in items) != destination_extents[d_key]:
                raise ModelingError(f"pd_handoff_destination_extent_mismatch:{request}:{d_key}")
            continue
        ordered = sorted(item.destination_byte_range for item in items if item.destination_byte_range)
        cursor = 0
        for d_lo, d_hi in ordered:
            if d_lo < cursor:
                raise ModelingError(
                    f"pd_handoff_destination_range_overlap:{request}:{d_key}:{d_lo}<{cursor}"
                )
            if d_lo > cursor:
                raise ModelingError(
                    f"pd_handoff_destination_range_gap:{request}:{d_key}:{cursor}->{d_lo}"
                )
            cursor = d_hi
        if cursor != destination_extents.get(d_key, 0):
            raise ModelingError(
                f"pd_handoff_destination_extent_mismatch:{request}:{d_key}:{cursor}"
            )


_REPLICA_TOKEN_RE = re.compile(r"(?:^|[@:_/-])r(\d+)(?=$|[@:_/-])")


def _qualify_published_scope(
    raw_scope: str, *, multi_replica: bool, rep: int, stage: int, rank: int,
) -> str:
    """Keep published tier/scope text while preserving physical replica ownership in DCP-DP cohorts."""
    text = str(raw_scope)
    if not multi_replica:
        return text
    matches = list(_REPLICA_TOKEN_RE.finditer(text.lower()))
    if matches and int(matches[-1].group(1)) == rep:
        return text
    return f"{text}:r{rep}:s{stage}:rank{rank}"


def _published_version(raw: PublishedValue) -> int:
    if isinstance(raw, (int, float, str)):
        return int(raw)
    raise ModelingError("pd_published_version_invalid")


def _make_pd_transfer_emitter(
    *,
    request: str,
    published: PublishedRows | None,
    prefill_mem: Memory,
    decode_mem: Memory,
    prefill_rep: int,
    decode_rep: int,
    src_rank_replica: Mapping[tuple[int, int], int] | None = None,
    dst_rank_replica: Mapping[tuple[int, int], int] | None = None,
    plane_bases: PlaneBases,
    source_extents: dict[tuple[int, str, int], int],
    destination_planes: PlaneBases,
    destination_offsets: dict[tuple[int, str, int], int],
    transfers: list[PDTransfer],
) -> _TransferEmitter:
    """Build the integer-byte ``PDTransfer`` emitter bound to one handoff plan."""
    src_rep_map = dict(src_rank_replica) if src_rank_replica else {}
    dst_rep_map = dict(dst_rank_replica) if dst_rank_replica else {}
    src_multi_rep = len(set(src_rep_map.values())) > 1
    dst_multi_rep = len(set(dst_rep_map.values())) > 1

    def emit(
        source_rank: int, destination_rank: int, component: str, payload: int, /, *,
        source_stage: int, destination_stage: int, layer: int, source_span: RowRange,
        destination_span: RowRange, source_tokens: RowRange, destination_tokens: RowRange,
        tier: _TransferTier = "hbm", source_storage: str, destination_storage: str,
        source_component: str | None = None, destination_component: str | None = None,
        source_size: int, source_displacement: int = 0, destination_size: int,
        destination_displacement: int = 0, row_count: int = 1, source_stride_bytes: int = 0,
        destination_stride_bytes: int = 0, tokens_per_row: int = 1,
    ) -> None:
        payload_i = exact_int_bytes(payload, f"pd_transfer_payload:{component}")
        if payload_i <= 0:
            return
        src_size_i = exact_int_bytes(source_size, f"pd_transfer_src_size:{component}")
        src_disp_i = exact_int_bytes(source_displacement, f"pd_transfer_src_disp:{component}")
        dst_size_i = exact_int_bytes(destination_size, f"pd_transfer_dst_size:{component}")
        dst_disp_i = exact_int_bytes(destination_displacement, f"pd_transfer_dst_disp:{component}")
        src_comp = source_component or component
        dst_comp = destination_component or component
        src_rec = _published_for(published, "prefill", request, layer, src_comp)
        dst_rec = _published_for(published, "decode", request, layer, dst_comp)
        src_rk = int(source_rank)
        dst_rk = int(destination_rank)
        src_st = int(source_stage)
        dst_st = int(destination_stage)
        src_rep = src_rep_map.get((src_st, src_rk), prefill_rep)
        dst_rep = dst_rep_map.get((dst_st, dst_rk), decode_rep)
        producer = (
            str(src_rec.get("output")) if src_rec and src_rec.get("output")
            else f"prefill:{request}:s{src_st}:l{layer}:{src_comp}"
        )
        output = (
            str(dst_rec.get("output")) if dst_rec and dst_rec.get("output")
            else f"decode:{request}:s{dst_st}:l{layer}:{dst_comp}"
        )
        src_ver_rep = (
            src_rep if (src_rep, request) in prefill_mem.request_versions
            else prefill_rep
        )
        dst_ver_rep = (
            dst_rep if (dst_rep, request) in decode_mem.request_versions
            else decode_rep
        )
        src_version = (
            _published_version(src_rec["version"]) if src_rec and src_rec.get("version") is not None
            else _component_versions(prefill_mem, src_ver_rep, request, layer, src_comp)
        )
        dst_version = (
            _published_version(dst_rec["version"]) if dst_rec and dst_rec.get("version") is not None
            else _component_versions(decode_mem, dst_ver_rep, request, layer, dst_comp)
        )
        default_src_stor = f"pd:kv:{request}:prefill:r{prefill_rep}:rank{src_rk}"
        default_dst_stor = f"pd:kv:{request}:decode:r{decode_rep}:rank{dst_rk}"
        default_host_stor = f"pd:host:{request}:decode:r{decode_rep}"
        eff_src_stor = (
            f"pd:kv:{request}:prefill:r{src_rep}:rank{src_rk}"
            if src_rep != prefill_rep and source_storage == default_src_stor
            else source_storage
        )
        if dst_rep != decode_rep and destination_storage == default_dst_stor:
            eff_dst_stor = f"pd:kv:{request}:decode:r{dst_rep}:rank{dst_rk}"
        elif dst_rep != decode_rep and destination_storage == default_host_stor:
            eff_dst_stor = f"pd:host:{request}:decode:r{dst_rep}"
        else:
            eff_dst_stor = destination_storage
        src_stor = str(src_rec["storage"]) if src_rec and src_rec.get("storage") else eff_src_stor
        dst_stor = str(dst_rec["storage"]) if dst_rec and dst_rec.get("storage") else eff_dst_stor
        row_bytes = payload_i // row_count
        src_extent = (row_count - 1) * source_stride_bytes + row_bytes
        dst_extent = (row_count - 1) * destination_stride_bytes + row_bytes
        src_offset = address(
            plane_bases, source_extents, (src_rk, src_stor, src_version),
            (int(layer), src_comp), src_size_i, src_disp_i, src_extent,
        )
        dst_offset = address(
            destination_planes, destination_offsets, (dst_rk, dst_stor, dst_version),
            (int(layer), dst_comp), dst_size_i, dst_disp_i, dst_extent,
        )
        transfers.append(PDTransfer(
            src_rk, dst_rk, payload_i,
            source_stage=src_st, destination_stage=dst_st,
            source_layers=(int(layer),), destination_layers=(int(layer),),
            component=component,
            source_version=src_version, destination_version=dst_version,
            source_heads=source_span, destination_heads=destination_span,
            source_token_span=source_tokens, destination_token_span=destination_tokens,
            producer=producer, output=output, destination_tier=tier,
            source_storage=src_stor, destination_storage=dst_stor,
            source_byte_range=(src_offset, src_offset + src_extent),
            destination_byte_range=(dst_offset, dst_offset + dst_extent),
            row_count=row_count, source_stride_bytes=source_stride_bytes,
            destination_stride_bytes=destination_stride_bytes, tokens_per_row=tokens_per_row,
            source_scope=(
                _qualify_published_scope(
                    str(src_rec["scope"]), multi_replica=src_multi_rep,
                    rep=src_rep, stage=src_st, rank=src_rk,
                )
                if src_rec and src_rec.get("scope")
                else f"prefill:r{src_rep}:s{src_st}:rank{src_rk}"
            ),
            destination_scope=(
                _qualify_published_scope(
                    str(dst_rec["scope"]), multi_replica=dst_multi_rep,
                    rep=dst_rep, stage=dst_st, rank=dst_rk,
                )
                if dst_rec and dst_rec.get("scope")
                else f"decode:r{dst_rep}:s{dst_st}:rank{dst_rk}"
            ),
        ))

    return emit


def _merged_intervals(intervals: Iterable[RowRange]) -> tuple[RowRange, ...]:
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _slice_kv_transfer(item: PDTransfer, lo: int, hi: int) -> PDTransfer:
    first, end = item.destination_token_span or (0, 0)
    if (lo, hi) == (first, end):
        return item
    src_first = item.source_token_span[0] if item.source_token_span else first
    ratio = item.tokens_per_row
    row_count = (end - first) // ratio
    row_bytes, remainder = divmod(item.payload_bytes, row_count)
    if remainder:
        raise ModelingError(f"pd_handoff_invalid_kv_row:{item.component}")
    skip, rows = (lo - first) // ratio, (hi - lo) // ratio
    source_stride = item.source_stride_bytes or row_bytes
    destination_stride = item.destination_stride_bytes or row_bytes
    if not item.source_byte_range or not item.destination_byte_range:
        raise ModelingError(f"pd_handoff_missing_byte_range:{item.component}")
    source = item.source_byte_range[0] + skip * source_stride
    destination = item.destination_byte_range[0] + skip * destination_stride
    return replace(
        item, payload_bytes=rows * row_bytes, row_count=rows,
        source_stride_bytes=source_stride, destination_stride_bytes=destination_stride,
        source_token_span=(src_first + (lo - first), src_first + (hi - first)),
        destination_token_span=(lo, hi),
        source_byte_range=(source, source + (rows - 1) * source_stride + row_bytes),
        destination_byte_range=(destination, destination + (rows - 1) * destination_stride + row_bytes),
    )


def _resolve_transfer_demand(
    request: str, tokens: int, page_tokens: int, source: int, destination: int,
    transfers: list[PDTransfer], receive_storage: _ReceiveStorage, demand: HandoffDemand | None,
) -> tuple[HandoffDemand, list[PDTransfer]]:
    """Intersect physical KV shards with missing pages and retain all terminal state."""
    kv = [item for item in transfers if item.component.removeprefix("draft.") in _TOKEN_ADDITIVE_COMPONENTS]
    terminal = [item for item in transfers if item.component.removeprefix("draft.") not in _TOKEN_ADDITIVE_COMPONENTS]
    state_bytes = sum(item.payload_bytes for item in terminal)
    pages = (tokens + page_tokens - 1) // page_tokens
    if demand is None:
        missing = _merged_intervals(
            (lo // page_tokens, (hi + page_tokens - 1) // page_tokens)
            for item in kv if (span := item.destination_token_span) for lo, hi in (span,) if hi > lo
        )
        return HandoffDemand(
            request, missing, sum(item.payload_bytes for item in kv), state_bytes, source, destination,
            receive_storage=receive_storage,
        ), transfers

    missing = demand.kv_missing_page_spans
    if (demand.request_id != request or demand.mandatory_terminal_state_bytes != state_bytes
            or any(not 0 <= lo < hi <= pages for lo, hi in missing)
            or _merged_intervals(missing) != missing):
        raise ModelingError(f"pd_handoff_demand_mismatch:{request}")
    needed_by_rank: defaultdict[int, list[RowRange]] = defaultdict(list)
    available_by_rank: defaultdict[int, list[RowRange]] = defaultdict(list)
    materialized_by_rank: defaultdict[int, list[RowRange]] = defaultdict(list)
    for _pool, rank, lo, hi in demand.kv_source_available_spans:
        available_by_rank[rank].append((lo, hi))
    for _pool, rank, lo, hi in demand.kv_dest_materialized_spans:
        materialized_by_rank[rank].append((lo, hi))
    for rank in available_by_rank:
        available_by_rank[rank] = list(_merged_intervals(available_by_rank[rank]))
    for rank in materialized_by_rank:
        materialized_by_rank[rank] = list(_merged_intervals(materialized_by_rank[rank]))
    for item in kv:
        first, end = item.destination_token_span or (0, 0)
        ratio = item.tokens_per_row
        first_page, end_page = first // page_tokens, (end + page_tokens - 1) // page_tokens
        for lo, hi in _uncovered_intervals(missing, first_page, end_page):
            if any(_uncovered_intervals(materialized_by_rank[item.destination_rank], lo, hi)):
                raise ModelingError(f"pd_handoff_destination_page_uncovered:{request}:{item.destination_rank}")
        index = max(0, bisect_right(missing, (first_page, end_page)) - 1)
        while index < len(missing):
            lo, hi = missing[index]
            if lo >= end_page:
                break
            lo, hi = max(lo, first_page), min(hi, end_page)
            if hi > lo:
                needed_by_rank[item.source_rank].append((lo, hi))
                start = max(first, lo * page_tokens // ratio * ratio)
                stop = min(end, hi * page_tokens // ratio * ratio)
                if stop > start:
                    terminal.append(_slice_kv_transfer(item, start, stop))
            index += 1
    for rank, ranges in needed_by_rank.items():
        for lo, hi in _merged_intervals(ranges):
            if any(_uncovered_intervals(available_by_rank[rank], lo, hi)):
                raise ModelingError(f"pd_handoff_source_page_uncovered:{request}:{rank}")
    if sum(item.payload_bytes for item in terminal) != demand.kv_transfer_bytes + state_bytes:
        raise ModelingError(f"pd_handoff_demand_bytes_mismatch:{request}")
    return demand, terminal


def _pd_handoff_binding(
    request: str, tokens: int, placement: Mapping[tuple[str, str], int],
    cases: Mapping[str, CaseSpec], memory: Mapping[str, Memory], execution: Mapping[str, _StageExecution],
    decode_local: Sequence[float], volume: int, demands: Mapping[str, float],
    shared_buffer_prefix: str | None = None, shared_buffer_capacity: float | None = None,
    published: PublishedRows | None = None, *, active_draft: _ActiveDraftHandoff | None = None,
    source_plane_bases_out: PlaneBases | None = None, receive_storage: _ReceiveStorage = "alias_final",
    demand: HandoffDemand | None = None,
) -> tuple[PDHandoff, tuple[int, ...], tuple[int, ...]]:
    """Bind actual source/destination layer, component, head and token integer ranges."""
    del decode_local
    prefill_exec = execution["prefill"]
    decode_exec = execution["decode"]
    prefill_rep = placement["prefill", request]
    decode_rep = placement["decode", request]
    prefill_case, decode_case = cases["prefill"], cases["decode"]
    prefill_p, decode_p = prefill_case.runtime.parallel, decode_case.runtime.parallel
    prefill_mem, decode_mem = memory["prefill"], memory["decode"]
    offload, offload_layers, hot_tokens = _sparse_offload_params(decode_mem, tokens)
    expected_volume = exact_int_bytes(volume, "pd_handoff_expected_volume")

    transfers: list[PDTransfer] = []
    destination_bytes: dict[int, int] = defaultdict(int)
    host_bytes: dict[int, int] = defaultdict(int)
    plane_bases: PlaneBases = {}
    source_extents: dict[tuple[int, str, int], int] = defaultdict(int)
    destination_planes: PlaneBases = {}
    destination_offsets: dict[tuple[int, str, int], int] = defaultdict(int)

    src_rank_replica: dict[tuple[int, int], int] = {}
    for st in range(max(1, int(prefill_p.pp))):
        for rk, owner_rep in _cohort_rank_replicas(prefill_exec, prefill_p, prefill_rep, st).items():
            src_rank_replica[(st, rk)] = owner_rep
    dst_rank_replica: dict[tuple[int, int], int] = {}
    dst_rep_by_rank: dict[int, int] = {}
    for st in range(max(1, int(decode_p.pp))):
        for rk, owner_rep in _cohort_rank_replicas(decode_exec, decode_p, decode_rep, st).items():
            dst_rank_replica[(st, rk)] = owner_rep
            dst_rep_by_rank[rk] = owner_rep

    emit = _make_pd_transfer_emitter(
        request=request, published=published,
        prefill_mem=prefill_mem, decode_mem=decode_mem,
        prefill_rep=prefill_rep, decode_rep=decode_rep,
        src_rank_replica=src_rank_replica, dst_rank_replica=dst_rank_replica,
        plane_bases=plane_bases, source_extents=source_extents,
        destination_planes=destination_planes, destination_offsets=destination_offsets,
        transfers=transfers,
    )

    for layer in prefill_case.model.layer_plans:
        _bind_layer_handoff(
            layer, int(layer.index),
            int(prefill_mem.layer_stage[layer.index]),
            int(decode_mem.layer_stage[layer.index]),
            request, tokens, published, emit, prefill_exec, decode_exec,
            prefill_rep, decode_rep, prefill_case, decode_case, prefill_p, decode_p,
            prefill_mem, decode_mem, offload, offload_layers, hot_tokens,
        )

    if active_draft is not None:
        body_len = len(prefill_case.model.layer_plans)
        if active_draft.inherited:
            from mindie_agent.sim.catalog.cache_ownership import _draft_cache_parallel

            p_interleave = max(1, int(cp_interleave(Slot.of(prefill_case.runtime))))
            d_interleave = max(1, int(cp_interleave(Slot.of(decode_case.runtime))))
            p_draft_par = _draft_cache_parallel(
                prefill_case.model, prefill_p, active_draft.kind,
                interleave=p_interleave,
                block_size=max(1, int(prefill_case.runtime.kv_block_size or p_interleave)),
            )
            d_draft_par = _draft_cache_parallel(
                decode_case.model, decode_p, active_draft.kind,
                interleave=d_interleave,
                block_size=max(1, int(decode_case.runtime.kv_block_size or d_interleave)),
            )
            src_st = max(0, int(prefill_p.pp) - 1)
            dst_st = max(0, int(decode_p.pp) - 1)
            for idx, d_layer in enumerate(active_draft.d_draft_plans):
                _bind_layer_handoff(
                    d_layer, body_len + idx, src_st, dst_st,
                    request, active_draft.eff_tokens, published, emit,
                    prefill_exec, decode_exec, prefill_rep, decode_rep,
                    prefill_case, decode_case, p_draft_par, d_draft_par,
                    prefill_mem, decode_mem, False, set(), 0,
                    component_prefix="draft.",
                )
        else:
            _bind_non_inherited_draft_handoff(
                active_draft, body_len, request, emit, prefill_exec, decode_exec,
                prefill_rep, decode_rep, prefill_case, decode_case,
                prefill_mem, decode_mem, prefill_p, decode_p,
            )

    if source_plane_bases_out is not None:
        source_plane_bases_out.update(plane_bases)

    _verify_disjoint_integer_partition(
        request, transfers, source_extents, destination_offsets, expected_volume,
    )
    resolved_demand, transfers = _resolve_transfer_demand(
        request, tokens, decode_case.runtime.kv_block_size, prefill_rep, decode_rep,
        transfers, receive_storage, demand,
    )
    for item in transfers:
        totals = host_bytes if item.destination_tier == "host" else destination_bytes
        totals[item.destination_rank] += item.payload_bytes
    source_ranks = {item.source_rank for item in transfers}
    destination_ranks = set(destination_bytes) | set(host_bytes)
    buffers = (
        {rank: f"{shared_buffer_prefix}:rank{rank}" for rank in destination_ranks}
        if shared_buffer_prefix is not None
        else {
            rank: f"pd:kv:{request}:decode:r{dst_rep_by_rank.get(rank, decode_rep)}:rank{rank}"
            for rank in destination_ranks
        }
    )
    pool_caps = (
        {rank: exact_int_bytes(shared_buffer_capacity, "pd_shared_buffer_capacity")
         for rank in destination_bytes}
        if shared_buffer_capacity is not None else None
    )
    handoff = PDHandoff.build(
        request, transfers, memory_work=tuple(sorted(demands.items())),
        receive_capacity_bytes=dict(destination_bytes),
        receive_buffer_ids=buffers,
        receive_pool_capacity_bytes=pool_caps,
        receive_host_bytes=dict(host_bytes), demand=resolved_demand,
    )
    return handoff, tuple(sorted(source_ranks)), tuple(sorted(destination_ranks))


_ConsumerLookup = Callable[[int], Callable[[], None] | None]


def _consumer_release_done(engine: Engine, target: Event, on_consumer: _ConsumerLookup | None, rank: int) -> None:
    if target.done:
        return
    engine.resolve(target)
    if on_consumer is not None:
        callback = on_consumer(rank)
        if callback is not None:
            callback()


def _pending_release_targets(memory: Mapping[str, Memory]) -> tuple[Event, ...]:
    """Real hold/consumer events currently retaining this service's ledgers."""
    events = []
    for ledger in memory.values():
        for holds in ledger.async_consumer_holds.values():
            for snapshot in holds.values():
                for binding in snapshot.binding_fields:
                    event = binding.value
                    if binding.name == "event" and isinstance(event, Event) and not event.done:
                        events.append(event)
    return tuple(events)


def _register_consumer_release(
    engine: Engine, request: str, releases: Mapping[int, Event], device_complete: Event,
    on_consumer: _ConsumerLookup | None = None,
) -> None:
    """Bind the real decode device-complete event before Engine advance."""
    for rank, release in releases.items():
        if release.done:
            continue
        suffix = "" if len(releases) == 1 and rank == 1 else f":r{rank}"
        def on_release(_event: Event, target: Event = release, destination: int = rank) -> None:
            _consumer_release_done(engine, target, on_consumer, destination)

        engine.submit(
            f"pd:{request}:consumer_boundary{suffix}",
            after=(device_complete,),
            metadata=TaskSubmissionFields({"boundary": "pd_decode_consumer_release",
                      "request_id": request, "rank": rank}),
            on_complete=on_release)


class _CohortStageTopology:
    """Minimal disjoint stage-rank topology over one request's P or D shard cohort."""

    def __init__(self, parallel: ParallelSpec, *, machine: Hardware | None = None, rank_offset: int = 0) -> None:
        self._pp = max(1, int(parallel.pp))
        self._tp = max(1, int(parallel.tp))
        self._pcp = max(1, int(parallel.pcp))
        self._dcp_dp = max(1, int(parallel.dcp_dp_width or 1))
        self._local_width = max(1, self._tp * self._pcp)
        self._width = max(1, self._local_width * self._dcp_dp)
        self._dies = machine.dies if machine is not None else ()
        self._offset = int(rank_offset)

    def ranks(self, replica: int, stage: int) -> tuple[int, ...]:
        first_rep = (int(replica) // self._dcp_dp) * self._dcp_dp
        if self._dies:
            out: list[int] = []
            for dp_off in range(self._dcp_dp):
                rep_i = first_rep + dp_off
                start = (rep_i * self._pp + int(stage)) * self._local_width
                chunk = self._dies[start:start + self._local_width]
                if len(chunk) != self._local_width:
                    out = []
                    break
                out.extend(int(dev.rank) + self._offset for dev in chunk)
            if out:
                return tuple(out)
        base = self._offset + (int(replica) * self._pp + int(stage)) * self._width
        return tuple(range(base, base + self._width))


def _union_interval_length(intervals: Iterable[tuple[int, int]]) -> int:
    """Exact integer length of the union of half-open ``[lo, hi)`` byte intervals."""
    ordered = sorted(
        (int(lo), int(hi)) for lo, hi in intervals if int(hi) > int(lo)
    )
    if not ordered:
        return 0
    total = 0
    cur_lo, cur_hi = ordered[0]
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return total + (cur_hi - cur_lo)


def _summarize_unique_logical_handoff_bytes(
    handoff: PDHandoff, p_case: CaseSpec, p_topo: Topology | _CohortStageTopology, plane_bases: PlaneBases | None = None,
) -> tuple[int, int]:
    """Compute replica-deduplicated logical ``(total_bytes, non_token_state_bytes)``."""
    logical_row_units: dict[tuple[int, str] | tuple[int, str, int], RowRange] = {}
    logical_row_spans: defaultdict[tuple[int, str] | tuple[int, str, int], list[RowRange]] = defaultdict(list)
    logical_plane_spans: defaultdict[tuple[int, str, tuple[int, ...], tuple[int, ...]], list[RowRange]] = defaultdict(list)
    logical_state_spans: defaultdict[tuple[int, str, int] | tuple[int, str, str], list[RowRange]] = defaultdict(list)
    p_par = p_case.runtime.parallel
    p_rank_to_idx: dict[tuple[int, int], int] = {}
    for st in range(p_par.pp):
        for idx, rk in enumerate(p_topo.ranks(0, st)):
            p_rank_to_idx[(st, rk)] = idx

    def _plane_relative_range(item: PDTransfer, layer_id: int, bounds: RowRange) -> RowRange:
        lo, hi = bounds
        if plane_bases:
            b_key = (
                (int(item.source_rank), str(item.source_storage), int(item.source_version)),
                (int(layer_id), str(item.component)),
            )
            base = plane_bases.get(b_key)
            if base is not None:
                return (lo - int(base), hi - int(base))
        return (0, hi - lo)

    for item in handoff.transfers:
        layer_id = item.source_layers[0] if item.source_layers else 0
        raw_comp = item.component.removeprefix("draft.")
        if raw_comp in ROW_COMPONENTS and item.source_token_span:
            t_lo, t_hi = item.source_token_span
            if t_hi > t_lo:
                key = (layer_id, item.component)
                logical_row_spans[key].append((t_lo, t_hi))
                logical_row_units[key] = (item.payload_bytes, t_hi - t_lo)
        elif raw_comp in HEAD_COMPONENTS or raw_comp in {"gqa_k", "gqa_v"}:
            if item.source_token_span and item.source_heads:
                t_lo, t_hi = item.source_token_span
                h_lo, h_hi = item.source_heads
                if t_hi > t_lo and h_hi > h_lo:
                    n_units = (h_hi - h_lo) * (t_hi - t_lo)
                    for head_id in range(h_lo, h_hi):
                        h_key = (layer_id, item.component, head_id)
                        logical_row_spans[h_key].append((t_lo, t_hi))
                        logical_row_units[h_key] = (item.payload_bytes, n_units)
                    continue
            plane_key = (layer_id, item.component, item.source_heads, item.source_token_span)
            if item.source_byte_range:
                logical_plane_spans[plane_key].append(_plane_relative_range(item, layer_id, item.source_byte_range))
        elif raw_comp in SHARDED_STATE_COMPONENTS:
            s_idx = p_rank_to_idx.get((item.source_stage, item.source_rank), 0)
            layer_obj = (
                p_case.model.layer_plans[layer_id]
                if 0 <= layer_id < len(p_case.model.layer_plans) else None
            )
            attn = layer_obj.attention if layer_obj is not None else ""
            tp_n = max(1, int(p_par.tp))
            pcp_n = max(1, int(p_par.pcp))
            shard_id = ((s_idx % tp_n) * pcp_n + (s_idx // tp_n) % pcp_n) if attn == "kda" else (s_idx % tp_n)
            state_key = (layer_id, item.component, shard_id)
            if item.source_byte_range:
                logical_state_spans[state_key].append(_plane_relative_range(item, layer_id, item.source_byte_range))
        else:
            replicated_key = (layer_id, item.component, "rep")
            if item.source_byte_range:
                logical_state_spans[replicated_key].append(_plane_relative_range(item, layer_id, item.source_byte_range))
    unique_total = 0
    for row_key, spans in logical_row_spans.items():
        union_toks = _union_interval_length(spans)
        pay_ref, span_ref = logical_row_units[row_key]
        unique_total += (union_toks * pay_ref) // span_ref
    for spans in logical_plane_spans.values():
        unique_total += _union_interval_length(spans)
    unique_state = sum(_union_interval_length(spans) for spans in logical_state_spans.values())
    return int(unique_total + unique_state), int(unique_state)


@overload
def compute_pd_handoff_plan(
    prefill_case: CaseSpec | Mapping[str, JsonTree],
    decode_case: CaseSpec | Mapping[str, JsonTree],
    *, tokens: int, prefill_memory: Memory | None = None, decode_memory: Memory | None = None,
    connector_kind: str = "auto", strict_connector: Literal[False] = False,
) -> _HandoffPlan: ...


@overload
def compute_pd_handoff_plan(
    prefill_case: CaseSpec | Mapping[str, JsonTree],
    decode_case: CaseSpec | Mapping[str, JsonTree],
    *, tokens: int, prefill_memory: Memory | None = None, decode_memory: Memory | None = None,
    connector_kind: str = "auto", strict_connector: Literal[True],
) -> dict[str, PlainJsonValue]: ...


@overload
def compute_pd_handoff_plan(
    prefill_case: CaseSpec | Mapping[str, JsonTree],
    decode_case: CaseSpec | Mapping[str, JsonTree],
    *, tokens: int, prefill_memory: Memory | None = None, decode_memory: Memory | None = None,
    connector_kind: str = "auto", strict_connector: bool,
) -> _HandoffPlan | dict[str, PlainJsonValue]: ...


def compute_pd_handoff_plan(
    prefill_case: CaseSpec | Mapping[str, JsonTree],
    decode_case: CaseSpec | Mapping[str, JsonTree],
    *, tokens: int, prefill_memory: Memory | None = None, decode_memory: Memory | None = None,
    connector_kind: str = "auto", strict_connector: bool = False,
) -> _HandoffPlan | dict[str, PlainJsonValue]:
    """Return the physical plan, or its JSON projection for strict connector export."""
    plan = _compute_pd_handoff_plan(
        prefill_case, decode_case, tokens=tokens, prefill_memory=prefill_memory,
        decode_memory=decode_memory, connector_kind=connector_kind,
    )
    if strict_connector:
        return plain_json_object(wire_mapping(project_json(plan), "pd_handoff_plan_projection_invalid"))
    return plan


def _compute_pd_handoff_plan(
    prefill_case: CaseSpec | Mapping[str, JsonTree],
    decode_case: CaseSpec | Mapping[str, JsonTree],
    *, tokens: int, prefill_memory: Memory | None, decode_memory: Memory | None,
    connector_kind: str,
) -> _HandoffPlan:
    """[Cohesive-Pipeline] Compute exact integer shard-aware PD KV/Indexer/State/Draft handoff plan."""
    from ..capacity import Memory
    from ..structure import parse_case

    p_case = parse_case(prefill_case) if isinstance(prefill_case, Mapping) else prefill_case
    d_case = parse_case(decode_case) if isinstance(decode_case, Mapping) else decode_case
    conn_ok, resolved_conn, conn_reason = resolve_and_validate_pd_connector(
        d_case.model, p_case.runtime.parallel, d_case.runtime.parallel,
        deployment_mode="pd_disaggregated", connector_kind=connector_kind,
    )

    p_mem = prefill_memory if prefill_memory is not None else Memory(p_case)
    d_mem = decode_memory if decode_memory is not None else Memory(d_case)
    n_tokens = max(0, int(tokens))
    if n_tokens <= 0:
        return {
            "connector_kind": resolved_conn,
            "hybrid_connector_valid": bool(conn_ok),
            "hybrid_connector_reason": conn_reason,
            "total_transfer_bytes": 0,
            "unique_kv_bytes": 0,
            "unique_state_bytes": 0,
            "draft_kv_bytes": 0,
            "draft_state_bytes": 0,
            "hbm_transfer_bytes": 0,
            "host_transfer_bytes": 0,
            "per_layer_bytes": {},
            "tail_layer_bytes": 0,
            "source_rank_bytes": {},
            "destination_rank_bytes": {},
            "destination_hbm_rank_bytes": {},
            "destination_host_rank_bytes": {},
            "unique_source_rank_bytes": {},
            "unique_source_rank_state_bytes": {},
            "destination_rank_offset": 0,
            "source_ranks": (),
            "destination_ranks": (),
            "transfer_count": 0,
            "transfers": (),
        }

    demand = compute_expected_pd_handoff_demand(p_case, d_case, p_mem, d_mem, n_tokens)
    p_topo = _CohortStageTopology(p_case.runtime.parallel, machine=p_case.machine, rank_offset=0)
    d_offset = pd_destination_rank_offset(p_case, d_case)
    d_topo = _CohortStageTopology(d_case.runtime.parallel, machine=d_case.machine, rank_offset=d_offset)
    execution = {
        "prefill": _PlannedExecution(p_topo),
        "decode": _PlannedExecution(d_topo),
    }
    req_id = "__pd_handoff__"
    placement = {("prefill", req_id): 0, ("decode", req_id): 0}
    src_plane_bases: PlaneBases = {}
    handoff, src_ranks, dst_ranks = _pd_handoff_binding(
        req_id, n_tokens, placement,
        {"prefill": p_case, "decode": d_case},
        {"prefill": p_mem, "decode": d_mem},
        execution, demand.decode_local_stage_bytes, demand.total_volume_bytes, {},
        active_draft=demand.active_draft,
        source_plane_bases_out=src_plane_bases,
    )

    src_bytes: dict[int, int] = defaultdict(int)
    dst_bytes: dict[int, int] = defaultdict(int)
    dst_hbm_bytes: dict[int, int] = defaultdict(int)
    dst_host_bytes: dict[int, int] = defaultdict(int)
    per_layer: dict[int, int] = defaultdict(int)
    unique_ranges: dict[tuple[int, str, int], list[tuple[int, int]]] = defaultdict(list)
    unique_state_ranges: dict[tuple[int, str, int], list[tuple[int, int]]] = defaultdict(list)
    source_head_spans: defaultdict[tuple[int, str, int, tuple[int, ...], str, int], list[RowRange]] = defaultdict(list)
    source_head_units: dict[tuple[int, str, int, tuple[int, ...], str, int], int] = {}
    hbm_total = 0
    host_total = 0
    body_layers = len(p_case.model.layer_plans)
    for item in handoff.transfers:
        payload = item.transport_bytes
        src_bytes[item.source_rank] += payload
        dst_bytes[item.destination_rank] += payload
        if item.destination_tier == "host":
            host_total += payload
            dst_host_bytes[item.destination_rank] += payload
        else:
            hbm_total += payload
            dst_hbm_bytes[item.destination_rank] += payload
        layers_tup = item.source_layers or (0,)
        if len(layers_tup) == 1:
            per_layer[layers_tup[0]] += payload
        else:
            share = payload // len(layers_tup)
            for layer_idx in layers_tup:
                per_layer[layer_idx] += share
        if item.source_byte_range:
            key_r = (item.source_rank, item.source_storage, item.source_version)
            raw_comp = item.component.removeprefix("draft.")
            if item.source_stride_bytes and item.source_heads and item.source_token_span:
                h_lo, h_hi = item.source_heads
                for head in range(h_lo, h_hi):
                    key = (*key_r, item.source_layers, item.component, head)
                    source_head_spans[key].append(item.source_token_span)
                    source_head_units[key] = item.row_bytes // (h_hi - h_lo)
            else:
                unique_ranges[key_r].append(item.source_byte_range)
                if raw_comp not in _TOKEN_ADDITIVE_COMPONENTS:
                    unique_state_ranges[key_r].append(item.source_byte_range)

    unique_by_src: dict[int, int] = defaultdict(int)
    unique_state_by_src: dict[int, int] = defaultdict(int)
    for (rank, _storage, _version), spans in unique_ranges.items():
        unique_by_src[rank] += _union_interval_length(spans)
    for key, spans in source_head_spans.items():
        unique_by_src[key[0]] += _union_interval_length(spans) * source_head_units[key]
    for (rank, _storage, _version), spans in unique_state_ranges.items():
        unique_state_by_src[rank] += _union_interval_length(spans)
    unique_total, unique_state_total = _summarize_unique_logical_handoff_bytes(
        handoff, p_case, p_topo, src_plane_bases,
    )
    total_bytes = hbm_total + host_total
    if unique_total <= 0:
        unique_total = total_bytes
    body_layer_keys = [k for k in per_layer if k < body_layers]
    tail_key = max(body_layer_keys) if body_layer_keys else (max(per_layer) if per_layer else -1)
    tail_bytes = per_layer[tail_key] if tail_key >= 0 else 0

    return {
        "connector_kind": resolved_conn,
        "hybrid_connector_valid": bool(conn_ok),
        "hybrid_connector_reason": conn_reason,
        "total_transfer_bytes": int(total_bytes),
        "unique_kv_bytes": int(unique_total),
        "unique_state_bytes": int(unique_state_total),
        "draft_kv_bytes": int(demand.draft_kv_bytes),
        "draft_state_bytes": int(demand.draft_state_bytes),
        "hbm_transfer_bytes": int(hbm_total),
        "host_transfer_bytes": int(host_total),
        "per_layer_bytes": {int(k): int(v) for k, v in sorted(per_layer.items())},
        "tail_layer_bytes": int(tail_bytes),
        "source_rank_bytes": {int(k): int(v) for k, v in sorted(src_bytes.items())},
        "destination_rank_bytes": {int(k): int(v) for k, v in sorted(dst_bytes.items())},
        "destination_hbm_rank_bytes": {int(k): int(v) for k, v in sorted(dst_hbm_bytes.items())},
        "destination_host_rank_bytes": {int(k): int(v) for k, v in sorted(dst_host_bytes.items())},
        "unique_source_rank_bytes": {int(k): int(v) for k, v in sorted(unique_by_src.items())},
        "unique_source_rank_state_bytes": {int(k): int(v) for k, v in sorted(unique_state_by_src.items())},
        "destination_rank_offset": int(d_offset),
        "source_ranks": tuple(int(r) for r in src_ranks),
        "destination_ranks": tuple(int(r) for r in dst_ranks),
        "transfer_count": len(handoff.transfers),
        "transfers": handoff.transfers,
    }
