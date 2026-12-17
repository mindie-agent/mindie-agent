# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cache geometry, residency and handoff volume.

[Role] Derive stage and rank allocations for target and draft cache components.
[Invariants] Allocated payload, valid bytes and reserves stay distinct. Rank-local
  rows use explicit ownership when present, including uneven placement.
[Timeouts & Locks] Bounded by layers, page groups and ranks. No locks or I/O.
[Side-Effect Policy] Computes views of cache geometry without changing allocation holders.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import NotRequired, Protocol, TypedDict

from mindie_agent.sim.catalog.cache import (
    block_round,
    cache_component_split,
    cache_row_split,
    index_row_parts,
    layer_cache_components,
    local_kv_heads,
    owned_token_rows,
)
from mindie_agent.sim.catalog.cache_components import _context_shard_blocks
from mindie_agent.sim.catalog.cache_format import gqa_kv_formats
from mindie_agent.sim.catalog.cache_pages import CachePageGroup
from mindie_agent.sim.catalog.cache_pools import (
    REGIME_SHARED_SLAB_PRIVATE_AUX,
    REGIME_UNIFORM_INDEPENDENT,
    HybridPoolReceipt,
    _ceil_div,
    _draft_is_dcp_sharded,
    _draft_row_bytes_int,
    evaluate_hybrid_pool_receipt,
    resolve_pool_allocator_contract,
)
from mindie_agent.sim.catalog.context_parallel import (
    cp_interleave,
    dcp_indexer_sharded,
    layer_dcp_factors,
    owned_positions,
)
from mindie_agent.sim.ir import CacheDtypeBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_receipt import SparseKvOffloadOptions

from .residency import _MemoryWorkspaceMixin, memfabric_shared_host_bytes

_DCP_KV_SHARDED_COMPONENTS = frozenset({
    "gqa_kv", "mla_kv", "window", "compressed_kv",
})
_TARGET_KV_POOL_COMPONENTS = frozenset({
    "gqa_kv", "mla_kv", "window", "compressed_kv",
})
_INDEXER_POOL_COMPONENTS = frozenset({
    "index_k", "index_pool_tail", "index_compressor_state",
})
_RECURRENT_POOL_COMPONENTS = frozenset({
    "recurrent_state", "conv_state", "replay_records", "state_transient",
    "compressor_state", "ple_conv_state",
})
_COMPONENT_POOL_MAP = {
    **{name: "target_kv_bytes" for name in _TARGET_KV_POOL_COMPONENTS},
    **{name: "indexer_k_bytes" for name in _INDEXER_POOL_COMPONENTS},
    **{name: "recurrent_state_bytes" for name in _RECURRENT_POOL_COMPONENTS},
    "draft_kv": "draft_kv_bytes",
    "draft_state": "draft_state_bytes",
    "dcp_dp_cohort_kv": "target_kv_bytes",
    "dcp_dp_cohort_index": "indexer_k_bytes",
    "dcp_dp_cohort_draft": "draft_kv_bytes",
}


@dataclass(frozen=True, slots=True)
class _CohortBytes:
    kv: float = 0.0
    index: float = 0.0
    draft: float = 0.0

    @property
    def total(self) -> float:
        return self.kv + self.index + self.draft


@dataclass(frozen=True, slots=True)
class _CachePart:
    payload: float = 0.0
    scale: float = 0.0
    total: float = 0.0

    def __add__(self, other: _CachePart) -> _CachePart:
        return _CachePart(self.payload + other.payload, self.scale + other.scale, self.total + other.total)

    def to_wire(self) -> dict[str, float]:
        return {"payload": self.payload, "scale": self.scale, "total": self.total}


@dataclass(frozen=True, slots=True)
class _PagePart:
    alloc_payload: float = 0.0
    alloc_scale: float = 0.0
    valid_payload: float = 0.0
    valid_scale: float = 0.0

    def __add__(self, other: _PagePart) -> _PagePart:
        return _PagePart(
            self.alloc_payload + other.alloc_payload, self.alloc_scale + other.alloc_scale,
            self.valid_payload + other.valid_payload, self.valid_scale + other.valid_scale,
        )

    def to_wire(self) -> dict[str, float]:
        return {"alloc_payload": self.alloc_payload, "alloc_scale": self.alloc_scale,
                "valid_payload": self.valid_payload, "valid_scale": self.valid_scale}


@dataclass(frozen=True, slots=True)
class _CacheStageParts:
    totals: _CachePart
    components: Mapping[str, _CachePart]


@dataclass(frozen=True, slots=True)
class _PageStageParts:
    totals: _PagePart
    components: Mapping[str, _PagePart]


class _CacheComponents(TypedDict):
    stage: int
    allocated: dict[str, dict[str, float]]
    group_allocated: dict[str, dict[str, float]]
    valid: dict[str, dict[str, float]]


class _AllocationView(TypedDict):
    sequence_tokens: int
    basis: str
    allocated: dict[str, list[float]]
    valid: dict[str, list[float]]
    page_tail: dict[str, list[float]]
    access: dict[str, list[float]]
    components: list[_CacheComponents]
    page_groups: dict[str, list[float]]
    physical_rank: NotRequired[int]
    physical_ranks: NotRequired[list[_AllocationView]]


@dataclass(frozen=True, slots=True)
class _StageAllocation:
    allocated: _CacheStageParts
    valid: _CacheStageParts
    pages: _PageStageParts
    group_payload: float
    metadata: float
    access_metadata: float
    reserve: float

    @property
    def allocated_payload(self) -> float:
        return self.allocated.totals.payload + self.pages.totals.alloc_payload

    @property
    def allocated_scale(self) -> float:
        return self.allocated.totals.scale + self.pages.totals.alloc_scale

    @property
    def allocated_total(self) -> float:
        return self.allocated_payload + self.allocated_scale + self.reserve + self.metadata

    @property
    def valid_payload(self) -> float:
        return self.valid.totals.payload + self.pages.totals.valid_payload

    @property
    def valid_scale(self) -> float:
        return self.valid.totals.scale + self.pages.totals.valid_scale

    @property
    def valid_total(self) -> float:
        return self.valid_payload + self.valid_scale

    @property
    def tail_payload(self) -> float:
        return max(0.0, self.allocated_payload - self.valid_payload)

    @property
    def tail_scale(self) -> float:
        return max(0.0, self.allocated_scale - self.valid_scale)

    def components_wire(self, index: int) -> _CacheComponents:
        return {
            "stage": index,
            "allocated": {key: part.to_wire() for key, part in self.allocated.components.items()},
            "valid": {key: part.to_wire() for key, part in self.valid.components.items()},
            "group_allocated": {key: part.to_wire() for key, part in self.pages.components.items()},
        }


@dataclass(frozen=True, slots=True)
class _CacheAllocation:
    sequence_tokens: int
    physical_rank: Slot[int]
    stages: tuple[_StageAllocation, ...]
    physical_ranks: tuple[_CacheAllocation, ...] = ()

    def to_wire(self, *, include_components: bool = True) -> _AllocationView:
        stages = self.stages
        result: _AllocationView = {
            "sequence_tokens": self.sequence_tokens,
            "basis": "padded_cache_pages_separate_from_valid_access",
            "allocated": {
                "payload_bytes_per_stage_rank": [row.allocated_payload for row in stages],
                "scale_bytes_per_stage_rank": [row.allocated_scale for row in stages],
                "reserve_bytes_per_stage_rank": [row.reserve for row in stages],
                "metadata_bytes_per_stage_rank": [row.metadata for row in stages],
                "total_bytes_per_stage_rank": [row.allocated_total for row in stages],
            },
            "valid": {
                "payload_bytes_per_stage_rank": [row.valid_payload for row in stages],
                "scale_bytes_per_stage_rank": [row.valid_scale for row in stages],
                "total_bytes_per_stage_rank": [row.valid_total for row in stages],
            },
            "page_tail": {
                "payload_bytes_per_stage_rank": [row.tail_payload for row in stages],
                "scale_bytes_per_stage_rank": [row.tail_scale for row in stages],
                "reserve_bytes_per_stage_rank": [row.reserve for row in stages],
                "metadata_bytes_per_stage_rank": [max(0.0, row.metadata - row.access_metadata) for row in stages],
                "total_bytes_per_stage_rank": [row.tail_payload + row.tail_scale + row.reserve for row in stages],
            },
            "access": {
                "payload_bytes_per_stage_rank": [row.valid_payload for row in stages],
                "scale_bytes_per_stage_rank": [row.valid_scale for row in stages],
                "metadata_bytes_per_stage_rank": [row.access_metadata for row in stages],
                "total_bytes_per_stage_rank": [row.valid_total + row.access_metadata for row in stages],
            },
            "components": [row.components_wire(i) for i, row in enumerate(stages)] if include_components else [],
            "page_groups": {
                "payload_bytes_per_stage_rank": [row.group_payload for row in stages],
                "metadata_bytes_per_stage_rank": [row.metadata for row in stages],
                "access_metadata_bytes_per_stage_rank": [row.access_metadata for row in stages],
                "component_payload_bytes_per_stage_rank": [row.pages.totals.alloc_payload for row in stages],
                "component_scale_bytes_per_stage_rank": [row.pages.totals.alloc_scale for row in stages],
                "valid_component_payload_bytes_per_stage_rank": [row.pages.totals.valid_payload for row in stages],
                "valid_component_scale_bytes_per_stage_rank": [row.pages.totals.valid_scale for row in stages],
            },
        }
        if self.physical_rank.present:
            result["physical_rank"] = self.physical_rank.value
        if self.physical_ranks:
            result["physical_ranks"] = [
                row.to_wire(include_components=include_components) for row in self.physical_ranks
            ]
        return result


class _MemoryCacheMixin(_MemoryWorkspaceMixin, Protocol):
    def _memfabric_host_backing_bytes(self, payload: float) -> float:
        key_row, value_row = self._memfabric_host_rows
        if payload <= 0 or not (key_row and value_row):
            return payload
        rows = math.ceil(payload / (key_row + value_row))
        return float(memfabric_shared_host_bytes(rows * key_row, rows * value_row))

    def _synchronous_lookahead_tokens(self, phase: str) -> int:
        runtime = self.case.runtime
        if phase != "decode" or runtime.async_scheduling or not self.draft_kind:
            return 0
        proposals = self._max_speculative_proposals()
        return proposals + int(proposals > 0 and self.draft_kind in {"dflash", "dflash2"})

    def _kvpp_cache_adjustments(
        self, tokens: int, allocated_tokens: int, rank: int, query_tokens: int, phase: str,
        block_size: int | None, abi: CacheDtypeBinding,
    ) -> list[tuple[int, int, int, int]]:
        """Return stage deltas for KV and index capacity and valid payload."""
        case = self.case
        parallel = case.runtime.parallel
        owners = abi.kvpp_layer_owner_rank
        group_rank = rank % (parallel.tp * parallel.pcp)
        stage_deltas = [[0, 0, 0, 0] for _ in range(parallel.pp)]
        scratch = [(0, 0) for _ in range(parallel.pp)]
        for layer in case.model.layer_plans:
            stage = self.layer_stage[layer.index]
            amounts = []
            for count, padded in ((allocated_tokens, True), (tokens, False)):
                components = layer_cache_components(
                    case.model, layer, parallel, count, capacity_padded=padded,
                    interleave=block_size or cp_interleave(Slot.of(case.runtime)), block_size=Slot.of(block_size) if block_size is not None else EMPTY_SLOT,
                    rank=Slot.of(rank) if rank is not None else EMPTY_SLOT, owner_spans=Slot.of(self.rank_token_owners) if self.rank_token_owners is not None else EMPTY_SLOT, runtime=Slot.of(case.runtime),
                    query_tokens=Slot.of(query_tokens) if query_tokens is not None else EMPTY_SLOT, phase=phase,
                )
                amounts.append((
                    round(sum(components.get(name, 0) for name in _TARGET_KV_POOL_COMPONENTS)),
                    round(sum(components.get(name, 0) for name in _INDEXER_POOL_COMPONENTS)),
                ))
            allocated, valid = amounts
            if sum(allocated) > sum(scratch[stage]):
                scratch[stage] = allocated
            if owners[layer.index] != group_rank:
                for index, amount in enumerate((*allocated, *valid)):
                    stage_deltas[stage][index] -= amount
        slots = abi.kvpp_scratch_slots_per_rank
        return [
            (kv_alloc + slots * scratch_kv, idx_alloc + slots * scratch_idx, kv_valid, idx_valid)
            for (kv_alloc, idx_alloc, kv_valid, idx_valid), (scratch_kv, scratch_idx)
            in zip(stage_deltas, scratch, strict=True)
        ]

    def _effective_cache_query_tokens(self, query_tokens: int | None = None) -> int:
        # ``self.query_tokens`` already carries the shared DSpark ``[K+1]`` verify width.
        return self.query_tokens if query_tokens is None else max(1, int(query_tokens))

    def _dspark_c8_mla_kv_dtype(self, model: ModelSpec) -> str | None:
        if self.draft_kind != "dspark" or not model.auxiliary.present:
            return None
        dspark = model.auxiliary.value.dspark
        if not dspark.present or dspark.value.attention_kind.strip().lower() != "mla":
            return None
        rt = self.case.runtime
        if (not rt.speculative_input.latent_moe_dspark_c8_mla
                or rt.stack_context.raw_eager):
            return None
        arch = str(
            self.case.machine.arch_family
            or rt.stack_context.target_arch
            or ""
        ).strip().lower()
        if arch == "a5":
            return "fp8_e4m3"
        if arch == "a3":
            return "int8"
        return None

    def _model_with_effective_draft_kv(self, model: ModelSpec) -> ModelSpec:
        c8_dt = self._dspark_c8_mla_kv_dtype(model)
        if c8_dt is None:
            return model
        auxiliary = model.auxiliary.value
        dspark = auxiliary.dspark.value
        src = dict(dspark.source or ())
        if "kv_dtype" in src and src["kv_dtype"] is not None and str(src["kv_dtype"]).strip():
            return model
        src.update(kv_dtype=c8_dt)
        return replace(
            model,
            auxiliary=Slot.of(replace(auxiliary, dspark=Slot.of(replace(dspark, source=tuple(src.items()))))),
        )

    def _effective_draft_row_bytes(self, model: ModelSpec, draft: DraftSpec, *, tp: int) -> int:
        c8_dt = self._dspark_c8_mla_kv_dtype(model)
        if c8_dt == "fp8_e4m3":
            latent = int(draft.kv_lora_rank or 0)
            rope = int(draft.qk_rope_head_dim or 0)
            width = int(draft.kv_cache_elements or (latent + rope))
            return width * int(dtype_bytes("fp8_e4m3"))
        eff_model = self._model_with_effective_draft_kv(model)
        eff_draft = (eff_model.auxiliary.value.dspark.value_or(draft) if eff_model.auxiliary.present else draft) if c8_dt else draft
        return _draft_row_bytes_int(eff_model, eff_draft, tp=tp)

    def _hybrid_pool_receipt(
        self,
        tokens: int,
        *,
        num_requests: int = 1,
        query_tokens: int | None = None,
        phase: str = "decode",
    ) -> HybridPoolReceipt | None:
        """Resolve exact integer hybrid-pool allocation when a non-uniform regime applies."""
        if (
            self.paired_sfa
            or self.pages.groups
            or not self.case.model.layer_plans
            or int(tokens) <= 0
            or int(num_requests) <= 0
        ):
            return None
        q_tok = self._effective_cache_query_tokens(query_tokens)
        eff_model = self._model_with_effective_draft_kv(self.case.model)
        receipt = evaluate_hybrid_pool_receipt(
            eff_model,
            self.case.runtime.parallel,
            int(tokens),
            num_requests=int(num_requests),
            runtime=Slot.of(self.case.runtime),
            draft_kind=Slot.of(self.draft_kind) if self.draft_kind is not None else EMPTY_SLOT,
            query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT,
            phase=phase,
        )
        if receipt.contract.pool_regime == REGIME_UNIFORM_INDEPENDENT:
            return None
        return receipt

    def _dp_cohort_extra_parts_by_stage(
        self,
        tokens: int,
        *,
        padded: bool = True,
        rank: int | None = None,
        query_tokens: int | None = None,
        phase: str = "decode",
        peer_count_override: int | None = None,
    ) -> list[_CohortBytes]:
        """Per-stage DP-cohort extra bytes split into ``(kv, index, draft)``."""
        p = self.case.runtime.parallel
        parts = [_CohortBytes() for _ in range(p.pp)]
        dp_width = int(p.dcp_dp_width or 1)
        if dp_width <= 1 or not self.case.model.layer_plans:
            return parts
        case, model = self.case, self.case.model
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        interleave = cp_interleave(Slot.of(case.runtime))
        sharded_idx = dcp_indexer_sharded(model, Slot.of(case.runtime))
        owner_spans = self.rank_token_owners if rank is not None else None
        for layer in model.layer_plans:
            _, _, layer_dp = layer_dcp_factors(layer, p)
            if layer_dp <= 1:
                continue
            components = layer_cache_components(
                model, layer, p, tokens, capacity_padded=padded,
                interleave=interleave, rank=Slot.of(rank) if rank is not None else EMPTY_SLOT, owner_spans=Slot.of(owner_spans) if owner_spans is not None else EMPTY_SLOT,
                runtime=Slot.of(case.runtime), query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT, phase=phase,
            )
            covered = self.pages.covered.get(layer.index, ()) if padded else ()
            stage = self.layer_stage[layer.index]
            scale = float(peer_count_override if peer_count_override is not None else (layer_dp - 1))
            for name, value in components.items():
                if name in covered:
                    continue
                if name in _DCP_KV_SHARDED_COMPONENTS:
                    parts[stage] = replace(parts[stage], kv=parts[stage].kv + float(value) * scale)
                elif name == "index_k" and sharded_idx:
                    parts[stage] = replace(parts[stage], index=parts[stage].index + float(value) * scale)
        if self.draft_kind and model.auxiliary.present and not self.paired_sfa:
            if self._uses_inherited_draft_cache(model):
                from mindie_agent.sim.catalog.draft import optional_draft_spec
                from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans

                draft = optional_draft_spec(model, self.draft_kind)
                draft_cap = self._draft_context_cap(draft)
                eff_tokens = min(int(tokens), draft_cap) if draft_cap > 0 else int(tokens)
                for d_plan in draft_layer_plans(model, self.draft_kind):
                    _, _, d_layer_dp = layer_dcp_factors(d_plan, p)
                    if d_layer_dp <= 1:
                        continue
                    d_comps = layer_cache_components(
                        model, d_plan, p, eff_tokens, capacity_padded=padded,
                        interleave=interleave, rank=Slot.of(rank) if rank is not None else EMPTY_SLOT, owner_spans=Slot.of(owner_spans) if owner_spans is not None else EMPTY_SLOT,
                        runtime=Slot.of(case.runtime), query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT, phase=phase,
                    )
                    d_scale = float(
                        peer_count_override if peer_count_override is not None else (d_layer_dp - 1)
                    )
                    for name, value in d_comps.items():
                        if name in _DCP_KV_SHARDED_COMPONENTS or (name == "index_k" and sharded_idx):
                            parts[-1] = replace(parts[-1], draft=parts[-1].draft + float(value) * d_scale)
            else:
                draft_kv, draft_sharded = self._non_inherited_draft_cache_bytes(
                    model, tokens, padded=padded, rank=rank,
                )
                if draft_sharded and draft_kv > 0.0:
                    d_scale = float(
                        peer_count_override if peer_count_override is not None else (dp_width - 1)
                    )
                    parts[-1] = replace(parts[-1], draft=parts[-1].draft + draft_kv * d_scale)
        return parts

    def _dp_cohort_extra_by_stage(
        self,
        tokens: int,
        *,
        padded: bool = True,
        rank: int | None = None,
        query_tokens: int | None = None,
        phase: str = "decode",
        peer_count_override: int | None = None,
    ) -> list[float]:
        """Extra per-DP-sequence KV bytes hosted on one die from ``dcp_dp_width > 1``."""
        parts = self._dp_cohort_extra_parts_by_stage(
            tokens, padded=padded, rank=rank, query_tokens=query_tokens,
            phase=phase, peer_count_override=peer_count_override,
        )
        return [st.total for st in parts]

    def _rank_dp_cohort_cache_bytes(
        self,
        tokens: int,
        *,
        padded: bool = True,
        rank: int | None = None,
        query_tokens: int | None = None,
        phase: str = "decode",
    ) -> list[float]:
        """Unified physical-die cache bytes including DP-cohort KV and hybrid pools."""
        base = (
            list(self.cache_bytes(tokens, padded=padded, query_tokens=query_tokens, phase=phase))
            if rank is None
            else self._rank_cache_bytes(
                tokens, padded=padded, rank=int(rank), query_tokens=query_tokens, phase=phase,
            )
        )
        extra = self._dp_cohort_extra_by_stage(
            tokens, padded=padded, rank=rank, query_tokens=query_tokens, phase=phase,
        )
        return [float(b) + float(e) for b, e in zip(base, extra, strict=True)]

    def dp_cohort_cache_bytes(
        self, tokens: int, *, padded: bool = True,
        query_tokens: int | None = None, phase: str = "decode",
    ) -> tuple[float, ...]:
        """Per-DP-sequence HBM bytes on one die conserving DP-cohort DCP capacity."""
        return tuple(self._rank_dp_cohort_cache_bytes(
            tokens, padded=padded, rank=None, query_tokens=query_tokens, phase=phase,
        ))

    def _sum_unsubsumed_stage_bytes(
        self,
        tokens: int,
        *,
        padded: bool,
        rank: int | None,
        query_tokens: int,
        hybrid: HybridPoolReceipt | None,
        phase: str = "decode",
    ) -> list[float]:
        """Evaluate stage cache bytes via hybrid pool (when active) plus outside allocations."""
        case, model, p = self.case, self.case.model, self.case.runtime.parallel
        if hybrid is not None:
            result = [float(v) for v in hybrid.total_pool_bytes_by_stage]
            sub_layers = set(hybrid.contract.subsumed_layers)
            sub_comps = set(hybrid.contract.subsumed_components)
            sub_draft_kv = bool(hybrid.contract.subsumed_draft_kv)
            interleave = int(hybrid.contract.normalized_block_size)
            block_override: int | None = interleave
        else:
            result = (
                self.pages.allocation_stage_bytes(tokens, case.runtime.max_model_len, p.pp)
                if padded else [0.0] * p.pp
            )
            sub_layers = set()
            sub_comps = set()
            sub_draft_kv = False
            interleave = cp_interleave(Slot.of(case.runtime))
            block_override = None
        owner_spans = self.rank_token_owners if rank is not None else None
        if model.layer_plans:
            for layer in model.layer_plans:
                components = layer_cache_components(
                    model, layer, p, tokens, capacity_padded=padded,
                    interleave=interleave, block_size=Slot.of(block_override) if block_override is not None else EMPTY_SLOT,
                    rank=Slot.of(rank) if rank is not None else EMPTY_SLOT, owner_spans=Slot.of(owner_spans) if owner_spans is not None else EMPTY_SLOT,
                    runtime=Slot.of(case.runtime), query_tokens=Slot.of(query_tokens) if query_tokens is not None else EMPTY_SLOT, phase=phase,
                )
                covered = self.pages.covered.get(layer.index, ()) if padded else ()
                stage = self.layer_stage[layer.index]
                for name, value in components.items():
                    if name in covered:
                        continue
                    if hybrid is not None and int(layer.index) in sub_layers and name in sub_comps:
                        continue
                    result[stage] += float(value)
        mode = self.draft_kind
        if self.paired_sfa and mode and not padded:
            result[-1] += self._paired_draft_bytes(tokens, rank=rank, padded=False)
        elif mode and model.auxiliary.present and not self.paired_sfa:
            if self._uses_inherited_draft_cache(model):
                draft_kv, draft_state = self._inherited_draft_cache_parts(
                    model, tokens, padded=padded, rank=rank,
                    query_tokens=query_tokens, phase=phase,
                )
                result[-1] += draft_state + (0.0 if sub_draft_kv else draft_kv)
            elif not sub_draft_kv:
                draft_kv, _ = self._non_inherited_draft_cache_bytes(
                    model, tokens, padded=padded, rank=rank,
                )
                result[-1] += draft_kv
        return result

    def cache_bytes(self, tokens: int, *, padded: bool = True,
                    query_tokens: int | None = None,
                    phase: str = "decode") -> tuple[float, ...]:
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        hybrid = (
            self._hybrid_pool_receipt(tokens, num_requests=1, query_tokens=q_tok, phase=phase)
            if padded else None
        )
        return tuple(self._sum_unsubsumed_stage_bytes(
            tokens, padded=bool(padded), rank=None, query_tokens=q_tok,
            hybrid=hybrid, phase=phase,
        ))

    def _draft_context_cap(self, draft: DraftSpec) -> int:
        candidates = (draft.max_position_embeddings, self.case.runtime.speculative_input.draft_max_model_len)
        return min((cap for cap in candidates if cap > 0), default=0)

    def _resolve_draft_tp(self) -> int:
        """Resolve draft tensor-parallel degree strictly from typed speculative input."""
        rt = self.case.runtime
        spec_in = rt.speculative_input
        if spec_in.speculative_contract.present and spec_in.speculative_contract.value.draft_tp > 0:
            return spec_in.speculative_contract.value.draft_tp
        if spec_in.speculative_draft_tensor_parallel_size > 0:
            return spec_in.speculative_draft_tensor_parallel_size
        return max(1, int(rt.parallel.tp))

    def _draft_dcp_rank(self, rank: int, cp: int) -> int:
        p = self.case.runtime.parallel
        pcp_f = max(1, int(p.dcp_pcp_factor or 1))
        tp_g = max(1, int(p.dcp_tp_gather or 1))
        dp_w = max(1, int(p.dcp_dp_width or 1))
        tp_dim = max(1, int(p.tp))
        pcp_dim = max(1, int(p.pcp))
        pp_dim = max(1, int(p.pp))
        dp_dim = max(1, int(p.dp))
        r_int = int(rank)
        tp_i = r_int % tp_dim
        pcp_i = (r_int // tp_dim) % pcp_dim
        dp_i = (r_int // (tp_dim * pcp_dim * pp_dim)) % dp_dim
        if dp_w > 1:
            return ((dp_i % dp_w) * (pcp_f * tp_g) + (pcp_i % pcp_f) * tp_g + (tp_i % tp_g)) % cp
        return ((tp_i % tp_g) * pcp_f + (pcp_i % pcp_f)) % cp

    def _draft_owned_rows(
        self,
        eff_tokens: int,
        block: int,
        draft_cp: int,
        *,
        padded: bool,
        rank: int | None,
        interleave: int | None = None,
    ) -> int:
        """Exact integer token rows owned by one rank for draft KV under CP/T05."""
        tokens_int = max(0, int(eff_tokens))
        page_blk = max(1, int(block))
        stride = max(1, int(interleave if interleave is not None else page_blk))
        cp = max(1, int(draft_cp))
        if cp <= 1:
            return int(block_round(tokens_int, page_blk) if padded else tokens_int)
        if rank is not None and self.rank_token_owners is not None:
            owned = owned_token_rows(tokens_int, Slot.of(self.rank_token_owners), int(rank)).value_or(0)
            return int(block_round(owned, page_blk) if padded else owned)
        if rank is not None:
            if tokens_int <= 0:
                return 0
            cp_rank = self._draft_dcp_rank(int(rank), cp)
            exact = owned_positions(0, tokens_int - 1, cp, stride, cp_rank)
            return int(block_round(exact, page_blk) if padded else exact)
        if self.rank_token_owners is not None:
            worst = (
                max(
                    owned_token_rows(tokens_int, Slot.of(self.rank_token_owners), idx).value_or(0)
                    for idx in range(len(self.rank_token_owners))
                )
                if self.rank_token_owners else 0
            )
            return int(block_round(worst, page_blk) if padded else worst)
        if padded:
            if tokens_int <= 0:
                return 0
            if stride == page_blk:
                return int(_context_shard_blocks(tokens_int, page_blk, cp))
            worst = max(owned_positions(0, tokens_int - 1, cp, stride, r) for r in range(cp))
            return int(block_round(worst, page_blk))
        return int(_ceil_div(tokens_int, cp))

    def _non_inherited_draft_cache_bytes(
        self, model: ModelSpec, tokens: int, *, padded: bool, rank: int | None = None,
    ) -> tuple[float, bool]:
        """Return ``(draft_kv_bytes, draft_is_dcp_sharded)`` honoring draft TP/quant/CP/cap."""
        from mindie_agent.sim.catalog.draft import optional_draft_spec

        case, p = self.case, self.case.runtime.parallel
        draft = optional_draft_spec(model, self.draft_kind)
        draft_cap = self._draft_context_cap(draft)
        eff_tokens = min(int(tokens), draft_cap) if draft_cap > 0 else int(tokens)
        interleave = max(1, int(cp_interleave(Slot.of(case.runtime))))
        page_block = max(1, int(case.runtime.kv_block_size or interleave))
        draft_tp = self._resolve_draft_tp()
        row_bytes = self._effective_draft_row_bytes(model, draft, tp=draft_tp)
        draft_sharded = _draft_is_dcp_sharded(
            model, p, self.draft_kind,
            dcp=int(p.cp or 1),
            draft_page=page_block * row_bytes,
        )
        draft_cp = int(p.cp) if draft_sharded else 1
        rows = self._draft_owned_rows(
            eff_tokens, page_block, draft_cp,
            padded=padded, rank=rank, interleave=interleave,
        )
        return float(rows * row_bytes * int(draft.layers)), draft_sharded

    def _uses_inherited_draft_cache(self, model: ModelSpec) -> bool:
        """True when draft KV/state follows the declared draft LayerPlans."""
        from mindie_agent.sim.catalog.cache import uses_inherited_draft_cache
        return (not self.paired_sfa
                and uses_inherited_draft_cache(model, self.draft_kind))

    def _inherited_draft_cache_parts(
        self, model: ModelSpec, tokens: int, *, padded: bool, rank: int | None = None,
        query_tokens: int | None = None, phase: str = "decode",
    ) -> tuple[float, float]:
        """Draft KV and recurrent state from inherited plans, honoring context cap."""
        from mindie_agent.sim.catalog.cache_ownership import draft_cache_components
        from mindie_agent.sim.catalog.draft import optional_draft_spec

        draft = optional_draft_spec(model, self.draft_kind)
        draft_cap = self._draft_context_cap(draft)
        eff_tokens = min(tokens, draft_cap) if draft_cap > 0 else tokens
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        owners = self.rank_token_owners if rank is not None else None
        values = draft_cache_components(
            model, self.case.runtime.parallel, draft_kind=self.draft_kind,
            sequence_tokens=eff_tokens, capacity_padded=padded,
            runtime=Slot.of(self.case.runtime), rank=Slot.of(rank) if rank is not None else EMPTY_SLOT,
            owner_spans=Slot.of(owners) if owners is not None else EMPTY_SLOT,
            query_tokens=Slot.of(q_tok), phase=phase,
        )
        return values["draft_kv"], values["draft_state"]

    def _inherited_draft_cache_bytes(
        self, model: ModelSpec, tokens: int, *, padded: bool, rank: int | None = None,
        query_tokens: int | None = None,
    ) -> float:
        """Draft cache payload from the inherited plans, with T05 ownership."""
        draft_kv, draft_state = self._inherited_draft_cache_parts(
            model, tokens, padded=padded, rank=rank, query_tokens=query_tokens,
        )
        return draft_kv + draft_state

    def _group_cache_parts(
        self, tokens: int, rank: int | None = None,
        *, query_tokens: int | None = None, phase: str = "decode", capacity_tokens: int | None = None,
    ) -> list[_PageStageParts]:
        """Known physical and valid components inside declared page groups.

        Token-paged components use the group's allocated token slots for
        capacity and its valid/window span for content (both ordinary page
        groups and paired SFA groups).  With ``rank`` the valid components are
        that physical rank's owner rows, while every rank still holds the full
        allocated page slots.
        """
        case, model, p = self.case, self.case.model, self.case.runtime.parallel
        totals = [_PagePart() for _ in range(p.pp)]
        by_name: list[dict[str, _PagePart]] = [defaultdict(_PagePart) for _ in range(p.pp)]
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        by_index = {plan.index: plan for plan in model.layer_plans}
        block = max(1, int(case.runtime.kv_block_size or cp_interleave(Slot.of(case.runtime))))
        capacity = tokens if capacity_tokens is None else capacity_tokens
        for group in self.pages.groups:
            owned = self.pages.group_components(group)
            valid_tokens = group.valid_tokens(tokens, case.runtime.max_model_len)
            alloc_tokens = group.allocated_token_slots(capacity, case.runtime.max_model_len)
            history_pages = max(
                0,
                group.pages(capacity, case.runtime.max_model_len) - int(group.recycling_pages),
            )
            paired_local_alloc = (
                history_pages * block
                if (self.paired_sfa and not group.auxiliary and group.fixed_pages <= 0)
                else 0
            )
            for layer_index in group.layers:
                layer = by_index[layer_index]
                components = layer_cache_components(
                    model, layer, p, valid_tokens, capacity_padded=False,
                    interleave=cp_interleave(Slot.of(case.runtime)),
                    rank=Slot.of(rank) if rank is not None else EMPTY_SLOT, owner_spans=Slot.of(self.rank_token_owners) if self.rank_token_owners is not None else EMPTY_SLOT,
                    runtime=Slot.of(case.runtime), query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT, phase=phase,
                )
                stage = self.layer_stage[layer.index]
                for name in owned.get(layer_index, ()):
                    part = None
                    if not self.paired_sfa and name in {"gqa_kv", "mla_kv", "window"}:
                        part = self._group_token_component(
                            model, layer, p, group, name, valid_tokens,
                            alloc_tokens, components, phase=phase,
                        )
                    elif self.paired_sfa and name in {"mla_kv", "index_k"} and paired_local_alloc > 0:
                        part = self._paired_group_token_component(
                            model, layer, p, name, paired_local_alloc, components, phase=phase,
                        )
                    if part is None:
                        value = components.get(name, 0.0)
                        if value <= 0.0:
                            continue
                        payload, scale = cache_component_split(
                            model, layer, p, name, value, phase=phase)
                        alloc_payload = valid_payload = payload
                        alloc_scale = valid_scale = scale
                    else:
                        alloc_payload, alloc_scale, valid_payload, valid_scale = part
                    contribution = _PagePart(alloc_payload, alloc_scale, valid_payload, valid_scale)
                    totals[stage] += contribution
                    by_name[stage][name] += contribution
        if self.paired_sfa and self.draft_kind:
            alloc_draft = self._paired_draft_bytes(capacity, rank=rank, padded=True)
            valid_draft = self._paired_draft_bytes(tokens, rank=rank, padded=False)
            draft = _PagePart(alloc_payload=alloc_draft, valid_payload=valid_draft)
            totals[-1] += draft
            by_name[-1].update(draft_kv=draft)
        return [_PageStageParts(total, MappingProxyType(dict(parts)))
                for total, parts in zip(totals, by_name, strict=True)]

    def _paired_group_token_component(
        self, model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec, name: str, alloc_local_rows: int,
        components: dict[str, float], *, phase: str = "decode",
    ) -> tuple[float, float, float, float] | None:
        """Separate allocated local slots from rank-local valid rows in paired SFA."""
        if name == "mla_kv":
            if layer.attention != "mla" or layer.cache_kind != "dense":
                return None
            payload_b, scale_b = cache_row_split(
                model, "mla_kv", layer.cache_row_elements, plan=Slot.of(layer) if layer is not None else EMPTY_SLOT, phase=phase,
            )
        elif name == "index_k":
            if not layer.owns_index_k:
                return None
            p_b, s_b, pad_b = index_row_parts(model, layer.index_dim, plan=Slot.of(layer), phase=phase or "")
            payload_b, scale_b = float(p_b), float(s_b + pad_b)
        else:
            return None
        valid_value = float(components.get(name, 0.0))
        if valid_value > 0.0:
            valid_payload, valid_scale = cache_component_split(
                model, layer, parallel, name, valid_value, phase=phase,
            )
        else:
            valid_payload = valid_scale = 0.0
        return (
            float(alloc_local_rows) * payload_b,
            float(alloc_local_rows) * scale_b,
            valid_payload,
            valid_scale,
        )

    def _paired_draft_bytes(
        self, tokens: int, *, rank: int | None = None, padded: bool = False,
    ) -> float:
        """Draft KV bytes inside paired SFA honoring draft TP, exact integer CP, and cap."""
        from mindie_agent.sim.catalog.draft import optional_draft_spec
        from mindie_agent.sim.catalog.paired_sfa import draft_row

        p = self.case.runtime.parallel
        draft = optional_draft_spec(self.case.model, self.draft_kind)
        draft_cap = self._draft_context_cap(draft)
        max_len = int(self.case.runtime.max_model_len or 0)
        eff_tokens = min(int(tokens), max_len) if max_len > 0 else int(tokens)
        eff_tokens = min(eff_tokens, draft_cap) if draft_cap > 0 else eff_tokens
        draft_tp = self._resolve_draft_tp()
        c8_dt = self._dspark_c8_mla_kv_dtype(self.case.model)
        row_bytes = (
            self._effective_draft_row_bytes(self.case.model, draft, tp=draft_tp)
            if c8_dt is not None
            else int(draft_row(self.case.model, draft, tp=draft_tp))
        )
        interleave = max(1, int(cp_interleave(Slot.of(self.case.runtime))))
        block = max(1, int(self.case.runtime.kv_block_size or interleave))
        sharded = _draft_is_dcp_sharded(
            self.case.model, p, self.draft_kind,
            dcp=int(p.cp or 1),
            draft_page=block * row_bytes,
        )
        draft_cp = int(p.cp) if sharded else 1
        rows = self._draft_owned_rows(
            eff_tokens, block, draft_cp,
            padded=padded, rank=rank, interleave=interleave,
        )
        return float(rows * row_bytes * int(draft.layers))

    def _group_token_component(
        self, model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec, group: CachePageGroup, name: str, valid_tokens: int,
        alloc_tokens: int, components: dict[str, float], *, phase: str = "decode",
    ) -> tuple[float, float, float, float] | None:
        """Rows/bytes for a token-paged component inside one group page."""
        del group
        if name == "gqa_kv":
            if (layer.attention not in {"gqa", "projection_only"}
                    or 0 <= layer.kv_owner_layer_id < layer.index):
                return None
            if name not in components and valid_tokens > 0:
                return None
            heads = local_kv_heads(layer.num_kv_heads, parallel.tp)
            key_fmt, val_fmt, is_shared = gqa_kv_formats(model, plan=Slot.of(layer), phase=phase)
            if is_shared:
                payload, scale = cache_row_split(
                    model, "gqa_kv", 2 * heads * layer.head_dim, plan=Slot.of(layer), phase=phase,
                )
            else:
                side = heads * layer.head_dim
                kp, ks, kpad = key_fmt.row_parts(side)
                vp, vs, vpad = val_fmt.row_parts(side)
                payload, scale = float(kp + vp), float(ks + kpad + vs + vpad)
        elif name == "mla_kv":
            if layer.attention != "mla" or layer.cache_kind != "dense":
                return None
            if name not in components and valid_tokens > 0:
                return None
            payload, scale = cache_row_split(
                model, "mla_kv", layer.cache_row_elements, plan=Slot.of(layer) if layer is not None else EMPTY_SLOT, phase=phase,
            )
        else:  # window
            if layer.attention != "mla" or not layer.window:
                return None
            if name not in components and valid_tokens > 0:
                return None
            payload, scale = cache_row_split(
                model, "window", layer.cache_row_elements, plan=Slot.of(layer) if layer is not None else EMPTY_SLOT, phase=phase,
            )
        alloc_rows = alloc_tokens
        valid_value = components.get(name, 0.0)
        if valid_value > 0.0:
            valid_payload, valid_scale = cache_component_split(
                model, layer, parallel, name, valid_value, phase=phase)
        else:
            valid_payload = valid_scale = 0.0
        return (alloc_rows * payload, alloc_rows * scale,
                valid_payload, valid_scale)

    def _kv_residency(
        self, tokens: int, *, query_tokens: int | None = None,
        phase: str = "decode",
    ) -> tuple[list[float], list[float], list[float]]:
        """(gross, HBM-resident, staging) KV bytes, same basis as resize."""
        gross = self._rank_dp_cohort_cache_bytes(
            tokens, padded=True, rank=None, query_tokens=query_tokens, phase=phase,
        )
        if self.kvc_hbm_ratio == 1.0:
            return gross, list(gross), [0.0] * len(gross)
        resident = [value * self.kvc_hbm_ratio for value in gross]
        staging = [
            value * (1.0 - self.kvc_hbm_ratio)
            for value in self._max_layer_cache_bytes(
                tokens, query_tokens=query_tokens, phase=phase,
            )
        ]
        return gross, resident, staging

    def _cache_component_breakdown(
        self, tokens: int, *, padded: bool, skip_covered: bool,
        rank: int | None = None, query_tokens: int | None = None,
        block_size_override: int | None = None, phase: str = "decode",
    ) -> list[_CacheStageParts]:
        """Per-stage component payload/scale split for one liveness view."""
        case, model, p = self.case, self.case.model, self.case.runtime.parallel
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        interleave = (
            int(block_size_override)
            if block_size_override is not None and int(block_size_override) > 0
            else cp_interleave(Slot.of(case.runtime))
        )
        shard_qsa = False
        qsa_parallel = p
        qsa_rows = tokens
        if p.pcp > 1 and not self.paired_sfa and not self.pages.groups and any(
            lp.attention == "gqa" and lp.indexer for lp in model.layer_plans
        ):
            contract = resolve_pool_allocator_contract(
                model, p,
                block_size=Slot.of(block_size_override) if block_size_override is not None else EMPTY_SLOT,
                runtime=Slot.of(case.runtime),
                query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT,
                phase=phase,
            )
            if contract.pool_regime == REGIME_SHARED_SLAB_PRIVATE_AUX and contract.context_shards > 1:
                shard_qsa = True
                qsa_parallel = ParallelSpec.from_mapping({
                    **p.to_dict(), "cp": 1, "dcp": 1, "pcp": 1, "cp_plan": "none",
                    "prefill_cp_plan": "none", "decode_cp_plan": "none",
                })
                cp_rank = 0 if rank is None else (
                    ((int(rank) // max(1, int(p.tp))) % max(1, int(p.pcp))) * max(1, int(p.cp))
                    + (int(rank) % max(1, int(p.cp)))
                ) % contract.context_shards
                qsa_rows = (
                    owned_positions(0, tokens - 1, contract.context_shards, contract.normalized_block_size, cp_rank)
                    if tokens > 0 else 0
                )
        totals = [_CachePart() for _ in range(p.pp)]
        by_name: list[dict[str, _CachePart]] = [defaultdict(_CachePart) for _ in range(p.pp)]
        for layer in model.layer_plans:
            qsa = shard_qsa and layer.attention == "gqa" and layer.indexer
            components = layer_cache_components(
                model, layer, qsa_parallel if qsa else p, qsa_rows if qsa else tokens, capacity_padded=padded,
                interleave=interleave, block_size=Slot.of(block_size_override) if block_size_override is not None else EMPTY_SLOT,
                rank=EMPTY_SLOT if qsa else (Slot.of(rank) if rank is not None else EMPTY_SLOT),
                owner_spans=EMPTY_SLOT if qsa else (Slot.of(self.rank_token_owners) if self.rank_token_owners is not None else EMPTY_SLOT),
                runtime=Slot.of(case.runtime), query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT, phase=phase,
            )
            covered = self.pages.covered.get(layer.index, ()) if skip_covered else ()
            stage = self.layer_stage[layer.index]
            for name, value in components.items():
                if name in covered:
                    continue
                payload, scale = cache_component_split(
                    model, layer, p, name, value, phase=phase)
                contribution = _CachePart(payload, scale, float(value))
                totals[stage] += contribution
                by_name[stage][name] += contribution
        mode = self.draft_kind
        if mode and model.auxiliary.present and not self.paired_sfa:
            draft_state = 0.0
            if self._uses_inherited_draft_cache(model):
                value, draft_state = self._inherited_draft_cache_parts(
                    model, tokens, padded=padded, rank=rank,
                    query_tokens=q_tok, phase=phase,
                )
            else:
                value, _ = self._non_inherited_draft_cache_bytes(
                    model, tokens, padded=padded, rank=rank)
            for key, amount in (("draft_kv", value), ("draft_state", draft_state)):
                if key == "draft_state" and amount <= 0.0:
                    continue
                contribution = _CachePart(float(amount), 0.0, float(amount))
                totals[-1] += contribution
                by_name[-1][key] += contribution
        return [_CacheStageParts(total, MappingProxyType(dict(parts)))
                for total, parts in zip(totals, by_name, strict=True)]

    def _rank_cache_bytes(
        self, tokens: int, *, padded: bool, rank: int,
        query_tokens: int | None = None, phase: str = "decode",
    ) -> list[float]:
        """Allocation bytes for one physical rank.

        With an explicit T05 owner partition or CP > 1, each rank owns its exact
        rows.  Paired SFA rank-local unpadded queries resolve per-rank valid
        bytes while padded pool quotes retain per-rank shared group pages.
        """
        if self.paired_sfa and padded:
            return list(self.cache_bytes(
                tokens, padded=True, query_tokens=query_tokens, phase=phase,
            ))
        if not self.paired_sfa and (self.rank_token_owners is None and int(self.case.runtime.parallel.cp) <= 1):
            return list(self.cache_bytes(
                tokens, padded=padded, query_tokens=query_tokens, phase=phase,
            ))
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        hybrid = (
            self._hybrid_pool_receipt(tokens, num_requests=1, query_tokens=q_tok, phase=phase)
            if padded else None
        )
        return self._sum_unsubsumed_stage_bytes(
            tokens, padded=bool(padded), rank=int(rank), query_tokens=q_tok,
            hybrid=hybrid, phase=phase,
        )

    def _rank_max_layer_cache_bytes(
        self, tokens: int, rank: int, *, query_tokens: int | None = None,
        phase: str = "decode",
    ) -> tuple[float, ...]:
        if self.rank_token_owners is None and int(self.case.runtime.parallel.cp) <= 1:
            return self._max_layer_cache_bytes(
                tokens, query_tokens=query_tokens, phase=phase,
            )
        model, p = self.case.model, self.case.runtime.parallel
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        result = [0.0] * p.pp
        for layer in model.layer_plans:
            comps = layer_cache_components(
                model, layer, p, tokens, capacity_padded=False,
                interleave=cp_interleave(Slot.of(self.case.runtime)),
                rank=Slot.of(int(rank)), owner_spans=Slot.of(self.rank_token_owners) if self.rank_token_owners is not None else EMPTY_SLOT,
                runtime=Slot.of(self.case.runtime), query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT, phase=phase,
            )
            st = self.layer_stage[layer.index]
            result[st] = max(result[st], float(sum(comps.values())))
        return tuple(result)

    def _kv_residency_ranks(
        self, tokens: int, *, query_tokens: int | None = None,
        phase: str = "decode",
    ) -> tuple[list[list[float]], list[list[float]]]:
        """(HBM-resident, staging) per stage and physical rank."""
        p = self.case.runtime.parallel
        if self.rank_token_owners is None and int(p.cp or 1) <= 1:
            _gross, stage_resident, stage_staging = self._kv_residency(
                tokens, query_tokens=query_tokens, phase=phase,
            )
            return (
                [[float(stage_resident[stage])] * self.width for stage in range(p.pp)],
                [[float(stage_staging[stage])] * self.width for stage in range(p.pp)],
            )
        resident = [[0.0] * self.width for _ in range(p.pp)]
        staging = [[0.0] * self.width for _ in range(p.pp)]
        for rank in range(self.width):
            gross = self._rank_dp_cohort_cache_bytes(
                tokens, padded=True, rank=rank, query_tokens=query_tokens, phase=phase,
            )
            layer_max = self._rank_max_layer_cache_bytes(
                tokens, rank, query_tokens=query_tokens, phase=phase,
            )
            for stage in range(p.pp):
                if self.kvc_hbm_ratio == 1.0:
                    resident[stage][rank] = float(gross[stage])
                    staging[stage][rank] = 0.0
                else:
                    resident[stage][rank] = float(gross[stage]) * self.kvc_hbm_ratio
                    staging[stage][rank] = (
                        float(layer_max[stage]) * (1.0 - self.kvc_hbm_ratio))
        return resident, staging

    def _kv_residency_cohort(
        self, replica: int, tokens: int, *, query_tokens: int | None = None,
        phase: str = "decode",
    ) -> tuple[list[list[list[float]]], list[list[list[float]]], dict[int, tuple[tuple[float, ...], ...]], dict[int, tuple[tuple[float, ...], ...]]]:
        """Single-request physical (HBM-resident, staging) across its cross-DP DCP cohort."""
        p = self.case.runtime.parallel
        dp_width = max(1, int(p.dcp_dp_width or 1))
        cohort_start = (int(replica) // dp_width) * dp_width
        cohort_end = min(int(p.dp), cohort_start + dp_width)
        res_all = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        stg_all = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        res_map: dict[int, tuple[tuple[float, ...], ...]] = {}
        stg_map: dict[int, tuple[tuple[float, ...], ...]] = {}
        for peer_rep in range(cohort_start, cohort_end):
            peer_res = [[0.0] * self.width for _ in range(p.pp)]
            peer_stg = [[0.0] * self.width for _ in range(p.pp)]
            for rank in range(self.width):
                cohort_rk = (peer_rep - cohort_start) * p.pp * self.width + rank
                if peer_rep == int(replica):
                    gross = self._rank_cache_bytes(
                        tokens, padded=True, rank=cohort_rk,
                        query_tokens=query_tokens, phase=phase,
                    )
                else:
                    gross = self._dp_cohort_extra_by_stage(
                        tokens, padded=True, rank=cohort_rk,
                        query_tokens=query_tokens, phase=phase, peer_count_override=1,
                    )
                layer_max = (
                    self._rank_max_layer_cache_bytes(
                        tokens, cohort_rk, query_tokens=query_tokens, phase=phase,
                    )
                    if self.kvc_hbm_ratio < 1.0 else (0.0,) * p.pp
                )
                for stage in range(p.pp):
                    if self.kvc_hbm_ratio == 1.0:
                        peer_res[stage][rank] = float(gross[stage])
                    else:
                        peer_res[stage][rank] = float(gross[stage]) * self.kvc_hbm_ratio
                        peer_stg[stage][rank] = float(layer_max[stage]) * (1.0 - self.kvc_hbm_ratio)
            res_all[peer_rep] = peer_res
            stg_all[peer_rep] = peer_stg
            res_map[peer_rep] = tuple(tuple(row) for row in peer_res)
            stg_map[peer_rep] = tuple(tuple(row) for row in peer_stg)
        return res_all, stg_all, res_map, stg_map

    def _allocation_view(
        self, tokens: int, *, rank: int | None = None,
    ) -> _CacheAllocation:
        """One physical rank's (or the legacy stage's) cache allocation view."""
        case, p = self.case, self.case.runtime.parallel
        hybrid = self._hybrid_pool_receipt(tokens, num_requests=1)
        eff_block = hybrid.contract.normalized_block_size if hybrid is not None else None
        allocated = self._cache_component_breakdown(
            tokens, padded=True, skip_covered=True, rank=rank,
            block_size_override=eff_block,
        )
        valid = self._cache_component_breakdown(
            tokens, padded=False, skip_covered=True, rank=rank,
            block_size_override=eff_block,
        )
        group_parts = self._group_cache_parts(tokens, rank=rank)
        group_payload = self.pages.stage_bytes(
            tokens, case.runtime.max_model_len, p.pp)
        group_metadata = self.pages.metadata_stage_bytes(
            tokens, case.runtime.max_model_len, p.pp)
        group_access_metadata = self.pages.access_metadata_stage_bytes(
            tokens, case.runtime.max_model_len, p.pp)
        hybrid_reserve = (
            [float(v) for v in hybrid.stride_reserve_by_stage]
            if hybrid is not None else [0.0] * p.pp
        )
        stages = tuple(
            _StageAllocation(
                alloc, used, pages, payload, metadata, access,
                max(0.0, payload - pages.totals.alloc_payload - pages.totals.alloc_scale) + extra,
            ) for alloc, used, pages, (payload, metadata, access), extra in zip(
                allocated, valid, group_parts,
                zip(group_payload, group_metadata, group_access_metadata, strict=True),
                hybrid_reserve, strict=True,
            )
        )
        expected = (list(self.cache_bytes(tokens)) if rank is None else
                    self._rank_cache_bytes(tokens, padded=True, rank=rank))
        if any(abs(row.allocated_total - amount) > max(1.0, abs(amount) * 1e-9)
               for row, amount in zip(stages, expected, strict=True)):
            raise ValueError("memory_cache_allocation_not_conserved")
        return _CacheAllocation(int(tokens), Slot.of(rank) if rank is not None else EMPTY_SLOT, stages)

    def rank_cache_allocation(self, tokens: int) -> tuple[_AllocationView, ...]:
        """Per-physical-rank allocated/valid/page-tail view (same ledger basis)."""
        p = self.case.runtime.parallel
        stage_world = max(1, int(p.dp)) * max(1, int(p.tp)) * max(1, int(p.pcp))
        spans_dp = self.rank_token_owners is None and bool(p.cp_spans_dp)
        rank_count = max(self.width, stage_world) if spans_dp else self.width
        if self.rank_token_owners is None and int(p.cp) <= 1:
            view = self._allocation_view(tokens)
            return tuple(view.to_wire() for _ in range(rank_count))
        return tuple(
            self._allocation_view(
                tokens, rank=(rank // self.width) * int(p.pp) * self.width + rank % self.width if spans_dp else rank,
            ).to_wire()
            for rank in range(rank_count)
        )

    def _cache_allocation(self, tokens: int) -> _CacheAllocation:
        result = self._allocation_view(tokens)
        if self.rank_token_owners is None:
            return result
        return replace(result, physical_ranks=tuple(
            self._allocation_view(tokens, rank=rank) for rank in range(self.width)
        ))

    def cache_allocation(self, tokens: int, *, include_components: bool = True) -> _AllocationView:
        """Physical cache allocation versus valid logical access.

        Page groups keep their known component row scales instead of being
        flattened to opaque payload.  Unknown group internals remain a declared
        group price.  Allocation metadata is charged for every reserved page;
        access metadata counts only pages touched by this valid span or a fixed
        ring's declared touched page.  ``physical_ranks`` carries each rank's
        exact allocated/valid/tail view when a T05 owner partition is supplied.
        """
        return self._cache_allocation(tokens).to_wire(include_components=include_components)

    def cache_pool_breakdown(
        self, tokens: int, *, padded: bool = True, query_tokens: int | None = None,
    ) -> dict[str, JsonValue]:
        """Pool-structured cache breakdown conserving ``cache_bytes(tokens, padded=padded)``."""
        case, model, p = self.case, self.case.model, self.case.runtime.parallel
        q_tok = self._effective_cache_query_tokens(query_tokens)
        hybrid = self._hybrid_pool_receipt(tokens, num_requests=1, query_tokens=q_tok) if padded else None
        eff_block = hybrid.contract.normalized_block_size if hybrid is not None else None
        stages = self._cache_component_breakdown(
            tokens, padded=padded, skip_covered=padded, query_tokens=q_tok,
            block_size_override=eff_block,
        )
        hybrid_reserve = (
            [float(v) for v in hybrid.stride_reserve_by_stage]
            if hybrid is not None else [0.0] * p.pp
        )
        group_parts = (
            self._group_cache_parts(tokens, query_tokens=q_tok)
            if padded and self.pages.groups else None
        )
        group_payload = (
            self.pages.stage_bytes(tokens, case.runtime.max_model_len, p.pp)
            if padded else [0.0] * p.pp
        )
        group_metadata = (
            self.pages.metadata_stage_bytes(tokens, case.runtime.max_model_len, p.pp)
            if padded else [0.0] * p.pp
        )
        by_component: dict[str, float] = {}
        stage_totals: list[float] = []
        pools = {
            "target_kv_bytes": 0.0,
            "indexer_k_bytes": 0.0,
            "recurrent_state_bytes": 0.0,
            "draft_kv_bytes": 0.0,
            "draft_state_bytes": 0.0,
            "page_reserve_bytes": 0.0,
            "page_metadata_bytes": 0.0,
        }
        for index in range(p.pp):
            stage_sum = 0.0
            merged: dict[str, float] = defaultdict(float)
            for name, detail in stages[index].components.items():
                merged[name] += detail.total
            if group_parts is not None:
                gp = group_parts[index]
                for name, page_part in gp.components.items():
                    amount = page_part.alloc_payload + page_part.alloc_scale
                    merged[name] += amount
                reserve = max(
                    0.0,
                    float(group_payload[index]) - gp.totals.alloc_payload - gp.totals.alloc_scale,
                )
            else:
                reserve = (float(group_payload[index]) if padded else 0.0) + hybrid_reserve[index]
            meta_bytes = float(group_metadata[index]) if padded else 0.0
            if self.paired_sfa and self.draft_kind and not padded:
                draft_val = float(self._paired_draft_bytes(tokens))
                if index == p.pp - 1:
                    merged["draft_kv"] += draft_val
            for name, val in merged.items():
                by_component[name] = by_component.get(name, 0.0) + val
                stage_sum += val
                pool_key = _COMPONENT_POOL_MAP.get(name, "page_reserve_bytes")
                pools[pool_key] += val
            pools["page_reserve_bytes"] += reserve
            pools["page_metadata_bytes"] += meta_bytes
            stage_totals.append(stage_sum + reserve + meta_bytes)
        expected = list(self.cache_bytes(tokens, padded=padded, query_tokens=q_tok))
        if any(abs(a - b) > max(1.0, abs(b) * 1e-9) for a, b in zip(stage_totals, expected, strict=True)):
            raise ValueError("memory_cache_pool_breakdown_not_conserved")
        draft_cap = 0
        if self.draft_kind and model.auxiliary.present:
            from mindie_agent.sim.catalog.draft import optional_draft_spec
            draft_cap = self._draft_context_cap(optional_draft_spec(model, self.draft_kind))
        engram_host = tuple(self.engram_host_dram_bytes)
        return {
            "sequence_tokens": int(tokens),
            "padded": bool(padded),
            "query_tokens": int(q_tok),
            "draft_context_cap": int(draft_cap),
            "engram_cpu_offload": bool(case.runtime.engram_cpu_offload),
            "engram_host_dram_bytes": float(max(engram_host, default=0.0)),
            "by_component": {name: value for name, value in by_component.items()},
            "stage_totals_bytes": [value for value in stage_totals],
            "total_bytes": float(sum(stage_totals)),
            **pools,
        }

    def _max_layer_cache_bytes(
        self, tokens: int, *, query_tokens: int | None = None,
        phase: str = "decode",
    ) -> tuple[float, ...]:
        model, p = self.case.model, self.case.runtime.parallel
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        result = [0.0] * p.pp
        for layer in model.layer_plans:
            comps = layer_cache_components(
                model, layer, p, tokens, capacity_padded=False,
                interleave=cp_interleave(Slot.of(self.case.runtime)),
                runtime=Slot.of(self.case.runtime), query_tokens=Slot.of(q_tok) if q_tok is not None else EMPTY_SLOT, phase=phase)
            st = self.layer_stage[layer.index]
            result[st] = max(result[st], float(sum(comps.values())))
        return tuple(result)

    def host_dram_cache_bytes(
        self, tokens: int, *, padded: bool = True, query_tokens: int | None = None,
        phase: str = "decode",
    ) -> float:
        total = 0.0
        if self.sparse_budget.present:
            budget = self.sparse_budget.value
            eff_tokens = block_round(tokens, budget.block_size) if padded else tokens
            row_bytes = sum(self._memfabric_host_rows)
            if not row_bytes:
                row_bytes = budget.kv_row_bytes * len(budget.offload_layers)
            total += float(eff_tokens * row_bytes)
        ddr_ratio = self.offload_ratios.kvc_ddr_ratio
        if ddr_ratio > 0.0:
            p = self.case.runtime.parallel
            dp_width = max(1, int(p.dcp_dp_width or 1))
            if dp_width > 1:
                cohort_sum = 0.0
                for peer_idx in range(dp_width):
                    peer_local = 0.0
                    for rk in range(self.width):
                        cohort_rk = peer_idx * p.pp * self.width + rk
                        st_vals = (
                            self._rank_cache_bytes(
                                tokens, padded=padded, rank=cohort_rk,
                                query_tokens=query_tokens, phase=phase,
                            )
                            if peer_idx == 0
                            else self._dp_cohort_extra_by_stage(
                                tokens, padded=padded, rank=cohort_rk,
                                query_tokens=query_tokens, phase=phase,
                                peer_count_override=1,
                            )
                        )
                        peer_local += float(sum(st_vals))
                    cohort_sum += peer_local / float(self.width)
                total += cohort_sum * ddr_ratio
            else:
                gross_stages = self.cache_bytes(
                    tokens, padded=padded, query_tokens=query_tokens, phase=phase,
                )
                total += float(sum(gross_stages)) * ddr_ratio
        return total

    def pd_handoff_volume_and_stage_hbm(self, tokens: int) -> tuple[float, tuple[float, ...]]:
        """Compute SfaRemoteD2HConnector wire volume (D2D index_k + 1x RD2H mla_kv) and stage HBM write."""
        p = self.case.runtime.parallel
        cohort_width = p.tp * p.pcp * max(1, int(p.dcp_dp_width or 1))
        options = (self.sparse_budget.value.options.value_or(SparseKvOffloadOptions())
                   if self.sparse_budget.present else SparseKvOffloadOptions())
        if not self.sparse_budget.present or options.keep_device_kv_cache.value_or(False):
            local = self.cache_bytes(tokens, padded=False, query_tokens=1)
            return sum(local) * cohort_width, local
        budget = self.sparse_budget.value
        offload_set = set(budget.offload_layers)
        topk_buf = budget.topk_buffer_size
        use_copy_sfa = options.use_fused_copy_sfa.value_or(True)
        hot_tokens = min(tokens, topk_buf) if use_copy_sfa else 0
        stage_hbm = [0.0] * p.pp
        rd2h_bytes = 0.0
        for layer in self.case.model.layer_plans:
            components = layer_cache_components(
                self.case.model, layer, p, tokens, capacity_padded=False,
                interleave=cp_interleave(Slot.of(self.case.runtime)),
                runtime=Slot.of(self.case.runtime), query_tokens=Slot.of(1), phase="prefill",
            )
            st = self.layer_stage[layer.index]
            for name, val in components.items():
                if name == "mla_kv" and layer.index in offload_set:
                    rd2h_bytes += val * p.cp
                    live = min(tokens, layer.window) if layer.window else tokens
                    if hot_tokens and live:
                        stage_hbm[st] += val * min(hot_tokens, live) / live
                else:
                    stage_hbm[st] += val
        wire_volume = sum(stage_hbm) * cohort_width + rd2h_bytes
        return wire_volume, tuple(stage_hbm)
