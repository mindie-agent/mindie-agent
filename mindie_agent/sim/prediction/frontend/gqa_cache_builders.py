# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA KV cache publication and tensor ports."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree, owned_positions
from mindie_agent.sim.catalog.ops import barrier_op
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.op_contracts import KvPortGeometry
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    resolve_cp_rank_candidates,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import emit_pcp_kv_allgather
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import _store_cache
from mindie_agent.sim.prediction.frontend.index_cache_builders import SLOT_INDEX_BYTES
from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
    shared_kv_input as _shared_kv_input,
)
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _SharedKvInput(Protocol):
        def __call__(
            self, *, prefix: str, plan: LayerPlan, stage: int, views: Sequence[RequestView],
            cache_ids: Mapping[int, str], stage_of: Callable[[int], int], parallel: ParallelSpec,
            quant: QuantSpec, mode: str, model: ModelSpec, rank_candidates: tuple[int, ...],
            cp_interleave_size: int,
        ) -> tuple[list[OpSpec], str]: ...


shared_kv_input: _SharedKvInput = _shared_kv_input


def _view_store_q(view: RequestView) -> int:
    """Logical query tokens written to KV cache (0 for DP padding views)."""
    if view.padding:
        return 0
    return int(view.global_q_len or view.logical_q_len)


def _dcp_store_rows(
    views: Sequence[RequestView], *, store_dcp: int, parallel: ParallelSpec, cp_interleave_size: int,
    pcp_factor: int, tp_gather: int, dp_width: int, local_dp_pos: int,
    physical_rank: int | None, explicit_dp_cohort: bool, explicit_physical_rank: bool,
) -> int:
    """Rank-owned KV cache rows to scatter for ``views`` under DCP slot ownership."""
    store_ranks = resolve_cp_rank_candidates(
        parallel, eff_cp=store_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather,
        dp_width=dp_width, local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        explicit_dp_cohort=explicit_dp_cohort,
        explicit_physical_rank=explicit_physical_rank,
    )
    return max(
        (
            sum(
                0 if _view_store_q(v) <= 0 else (
                    _view_store_q(v) if store_dcp <= 1 else owned_positions(
                        v.context, v.context + _view_store_q(v) - 1,
                        store_dcp, cp_interleave_size, rank,
                    )
                )
                for v in views
            )
            for rank in store_ranks
        ),
        default=0,
    )


def _annotate_kv_cache_ports(
    ops: list[OpSpec],
    *,
    rows: int,
    kv_heads: int,
    key_dim: int,
    value_dim: int,
    key_fmt: CacheFormat,
    value_fmt: CacheFormat,
    shared_format: bool,
    cache_planes: int,
    port_role: str = "combined",
) -> None:
    """Attach explicit executed KV port/plane ownership (Dk, Dv, 1 slot table) to ops[-1]."""
    if not ops:
        return
    op = ops[-1]
    def plane(name: str, width: int, layout: CacheFormat) -> KvPortGeometry:
        return KvPortGeometry(
            PortName(name), kv_heads, width, DTypeCode(canonical_format(layout.dtype)),
            Slot.of(layout.row_bytes(kv_heads * width)),
        )

    ports: tuple[KvPortGeometry, ...]
    if shared_format and cache_planes == 2:
        ports = (plane("key", key_dim, key_fmt), plane("value", value_dim, value_fmt))
    elif port_role == "value":
        ports = (plane("value", value_dim, value_fmt),)
    else:
        ports = (plane("key", key_dim, key_fmt),)
    slot_dtype = Slot.of(DTypeCode.INT32 if len(ports) == 2 else DTypeCode.INT64)
    ops[-1] = replace(
        op,
        ports=replace(op.ports, kv_ports=ports),
        quant=replace(op.quant, slot_dtype=slot_dtype),
        execution=replace(
            op.execution,
            attention=replace(op.execution.attention, kv_plane_count=Slot.of(len(ports))),
            memory=replace(op.execution.memory, slot_table_bytes=Slot.of(float(rows * SLOT_INDEX_BYTES))),
        ),
    )


def _emit_idle_dcp_cache_store(
    ops: list[OpSpec], *, deps: tuple[str, ...], cohort_dec_views: Sequence[RequestView],
    parallel: ParallelSpec, prefix: str, stage: int, plan: LayerPlan,
    requests: tuple[str, ...], mode: str, cache_planes: int, kv_heads: int, width: int,
    v_width: int, quant: QuantSpec, cp_interleave_size: int, cacheless: bool, shared: bool,
    shared_format: bool, model: ModelSpec, key_fmt: CacheFormat, value_fmt: CacheFormat,
    pcp_factor: int, tp_gather: int, dp_width: int, local_dp_pos: int,
    physical_rank: int | None, explicit_dp_cohort: bool, explicit_physical_rank: bool,
) -> tuple[str, ...]:
    """Publish DCP-owned decode KV slots on an otherwise idle DP cohort member."""
    if cacheless or shared or not cohort_dec_views:
        return ()
    store_dcp = max(1, layer_dcp_degree(plan, parallel))
    store_rows = _dcp_store_rows(
        cohort_dec_views, store_dcp=store_dcp, parallel=parallel,
        cp_interleave_size=cp_interleave_size, pcp_factor=pcp_factor,
        tp_gather=tp_gather, dp_width=dp_width, local_dp_pos=local_dp_pos,
        physical_rank=physical_rank, explicit_dp_cohort=explicit_dp_cohort,
        explicit_physical_rank=explicit_physical_rank,
    )
    if store_rows <= 0:
        return ()
    kv_plane_width = (width + v_width) if cache_planes == 2 else (cache_planes * width)
    if shared_format:
        combined = _store_cache(
            ops, prefix=prefix, deps=deps, rows=store_rows,
            width=kv_plane_width * kv_heads, region="gqa_kv",
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            model=model, views=cohort_dec_views, kv_heads=kv_heads, head_width=width,
            parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
            shared_format=True, v_head_width=v_width, plan=plan)
        _annotate_kv_cache_ports(
            ops, rows=store_rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width,
            key_fmt=key_fmt, value_fmt=value_fmt, shared_format=True,
            cache_planes=cache_planes, port_role="combined",
        )
        return (combined,)
    key_store = _store_cache(
        ops, prefix=prefix, deps=deps, rows=store_rows, width=kv_heads * width,
        region="gqa_kv_key", name="cache_key", stage=stage, layer=plan.index, requests=requests,
        phase=mode, model=model, views=cohort_dec_views, kv_heads=kv_heads, head_width=width,
        parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
        shared_format=False, v_head_width=v_width, plan=plan)
    _annotate_kv_cache_ports(
        ops, rows=store_rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=False,
        cache_planes=1, port_role="key",
    )
    value_store = _store_cache(
        ops, prefix=prefix, deps=deps, rows=store_rows, width=kv_heads * v_width,
        region="gqa_kv_value", name="cache_value", stage=stage, layer=plan.index, requests=requests,
        phase=mode, model=model, views=cohort_dec_views, kv_heads=kv_heads, head_width=width,
        parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
        shared_format=False, v_head_width=v_width, plan=plan)
    _annotate_kv_cache_ports(
        ops, rows=store_rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=False,
        cache_planes=1, port_role="value",
    )
    return (key_store, value_store)


def _publish_gqa_cache(
    ops: list[OpSpec], rope: OpSpec, split_copies: Sequence[OpSpec], shared: bool,
    views: Sequence[RequestView], parallel: ParallelSpec, prefix: str, stage: int, plan: LayerPlan,
    requests: tuple[str, ...], mode: str, cache_planes: int, kv_heads: int, width: int,
    quant: QuantSpec, cp_interleave_size: int, cacheless: bool, cache_ids: Mapping[int, str] | None,
    stage_of: Callable[[int], int],
    shared_format: bool, model: ModelSpec, key_fmt: CacheFormat, value_fmt: CacheFormat, *,
    pcp_factor: int = 1, tp_gather: int = 1, dp_width: int = 1,
    local_dp_pos: int = 0, physical_rank: int | None = None,
    explicit_dp_cohort: bool = False, explicit_physical_rank: bool = False,
    cohort_dec_views: Sequence[RequestView] | None = None,
) -> tuple[int, bool, tuple[str, ...]]:
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    kv_plane_width = (width + v_width) if cache_planes == 2 else (cache_planes * width)
    valid = sum(int(view.logical_q_len) for view in views)
    store_ready = rope.op_id
    value_ready = (split_copies[VALUE_COPY].op_id
                   if split_copies and not shared else None)
    pcp_prefill = (
        not shared and parallel.pcp > 1
        and any(v.phase == "prefill" and _view_store_q(v) > 0 for v in views)
    )
    ops.append(rope)
    store_deps = (store_ready, value_ready) if value_ready else (store_ready,)
    pcp_decode = not shared and parallel.pcp > 1 and layer_dcp_degree(plan, parallel) <= 1
    gather_views = tuple(
        view for view in views
        if _view_store_q(view) > 0 and (view.phase == "prefill" or pcp_decode)
    )
    if parallel.pcp > 1 and not shared and gather_views:
        peer_rows, _ = pcp_uniform_peer_rows(
            gather_views, parallel.pcp,
            local_rows=sum(_view_store_q(view) for view in gather_views if view.phase == "decode"),
        )
        key_gather = emit_pcp_kv_allgather(
            op_id=prefix + ".kv_gather", source=rope.op_id,
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            rows=peer_rows, width=kv_heads * width, pcp=parallel.pcp, dtype=model.activation_dtype,
        )
        ops.append(key_gather)
        store_deps = (key_gather.op_id,)
        if cache_planes == 2:
            value_gather = emit_pcp_kv_allgather(
                op_id=prefix + ".value_gather", source=value_ready or prefix + ".qkv",
                stage=stage, layer=plan.index, requests=requests, phase=mode,
                rows=peer_rows, width=kv_heads * v_width, pcp=parallel.pcp, dtype=model.activation_dtype,
            )
            ops.append(value_gather)
            store_deps += (value_gather.op_id,)
    layer_dcp = layer_dcp_degree(plan, parallel) if not cacheless else 1
    store_dcp = max(1, layer_dcp)
    store_views = (
        tuple(v for v in views if v.phase == "prefill") + tuple(cohort_dec_views)
        if (dp_width > 1 and store_dcp > 1 and cohort_dec_views)
        else views
    )
    store_ranks = resolve_cp_rank_candidates(
        parallel, eff_cp=store_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather,
        dp_width=dp_width, local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        explicit_dp_cohort=explicit_dp_cohort,
        explicit_physical_rank=explicit_physical_rank,
    )
    store_rows = _dcp_store_rows(
        store_views, store_dcp=store_dcp, parallel=parallel,
        cp_interleave_size=cp_interleave_size, pcp_factor=pcp_factor,
        tp_gather=tp_gather, dp_width=dp_width, local_dp_pos=local_dp_pos,
        physical_rank=physical_rank, explicit_dp_cohort=explicit_dp_cohort,
        explicit_physical_rank=explicit_physical_rank,
    )
    store_ids: tuple[str, ...]
    if cacheless:
        store_ids = store_deps
    elif shared:
        extra, owner_ready = shared_kv_input(
            prefix=prefix, plan=plan, stage=stage, views=views,
            cache_ids=cache_ids or {}, stage_of=stage_of,
            parallel=parallel, quant=quant, mode=mode, model=model,
            rank_candidates=store_ranks, cp_interleave_size=cp_interleave_size)
        ops.extend(extra)
        readiness = barrier_op(
            op_id=prefix + ".shared_cache_ready", deps=(rope.op_id, owner_ready),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            recipe="shared_cache_dependency", shape=())
        ops.append(readiness)
        store_ids = (readiness.op_id,)
    elif shared_format:
        combined = _store_cache(
            ops, prefix=prefix, deps=store_deps, rows=store_rows,
            width=kv_plane_width * kv_heads, region="gqa_kv",
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            model=model, views=views, kv_heads=kv_heads, head_width=width,
            parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
            shared_format=True, v_head_width=v_width, plan=plan)
        _annotate_kv_cache_ports(
            ops, rows=store_rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width,
            key_fmt=key_fmt, value_fmt=value_fmt, shared_format=True,
            cache_planes=cache_planes, port_role="combined",
        )
        store_ids = (combined,)
    else:
        key_store = _store_cache(
            ops, prefix=prefix, deps=store_deps, rows=store_rows, width=kv_heads * width,
            region="gqa_kv_key", name="cache_key", stage=stage, layer=plan.index, requests=requests,
            phase=mode, model=model, views=views, kv_heads=kv_heads, head_width=width,
            parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
            shared_format=False, v_head_width=v_width, plan=plan)
        _annotate_kv_cache_ports(
            ops, rows=store_rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width,
            key_fmt=key_fmt, value_fmt=value_fmt, shared_format=False,
            cache_planes=1, port_role="key",
        )
        value_store = _store_cache(
            ops, prefix=prefix, deps=store_deps, rows=store_rows, width=kv_heads * v_width,
            region="gqa_kv_value", name="cache_value", stage=stage, layer=plan.index, requests=requests,
            phase=mode, model=model, views=views, kv_heads=kv_heads, head_width=width,
            parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
            shared_format=False, v_head_width=v_width, plan=plan)
        _annotate_kv_cache_ports(
            ops, rows=store_rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width,
            key_fmt=key_fmt, value_fmt=value_fmt, shared_format=False,
            cache_planes=1, port_role="value",
        )
        store_ids = (key_store, value_store)
    return valid, pcp_prefill, store_ids


VALUE_COPY = 0
