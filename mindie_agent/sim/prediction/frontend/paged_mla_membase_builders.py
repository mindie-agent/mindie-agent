# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare source split-core paged MLA attention calls."""
from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired, TypedDict, Unpack

import mindie_agent.sim.prediction.frontend.paged_mla_builders as family_paged_mla
import mindie_agent.sim.prediction.frontend.paged_mla_split_core_contract as paged_mla_membase
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.prediction.frontend.mla_head_builders import HeadPadding
    from mindie_agent.sim.prediction.frontend.paged_mla_builders import _Geometry
    from mindie_agent.sim.prediction.frontend.paged_mla_source_contract import _Dispatch, _WireValue
    from mindie_agent.sim.prediction.ssa_builder import SsaBridgePhase
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.invocation import Occurrence
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import ProgramFragment
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


    class _LayoutOptions(TypedDict, total=False):
        kv_splits: int
        query_layout: str
        cache_layout: str
        output_layout: str


    class _CacheOptions(_LayoutOptions, total=False):
        attention_scale: float | None
        attention_scale_source: str
        kv_owner: str
        kv_version: int | str | None
        kv_condition: str
        kv_producer: str
        kv_output: str
        kv_storage: str
        kv_span: Iterable[Iterable[int]] | None
        request_rank: int | None
        metadata_producer: str


    class _NativeOptions(_CacheOptions):
        views: Sequence[RequestView]
        plan: LayerPlan
        parallel: ParallelSpec
        runtime: Software | None
        padded_tokens: NotRequired[int | None]
        native_query_capacity: NotRequired[int | None]
        dispatch: NotRequired[_Dispatch]
        retained_kv_rows: NotRequired[int]
        source_host_dispatch: NotRequired[bool]
        implementation: NotRequired[str]
        branch: NotRequired[str]
        program_recipe: NotRequired[str]
        query_dtype: NotRequired[str]
        cache_dtype: NotRequired[str]
        output_dtype: NotRequired[str | None]
        quant_scales: NotRequired[_WireValue]
        occurrence: NotRequired[Occurrence | None]


    class _ValidationOptions(_LayoutOptions):
        views: Iterable[RequestView]
        plan: LayerPlan
        parallel: ParallelSpec
        model: ModelSpec
        quant: QuantSpec
        padded_tokens: int | None


    class _LoweringOptions(_CacheOptions):
        views: Sequence[RequestView]
        plan: LayerPlan
        heads: int
        runtime: Software
        query: str
        rotary: str | None
        store: str
        head_contract: NotRequired[HeadPadding | Mapping[str, int | str] | None]


IMPLEMENTATION = paged_mla_membase.IMPLEMENTATION


BRANCH = 'arch22_bf16_noquant_mla'


PROGRAM_RECIPE = 'mindie_agent.sim.prediction.paged_mla_membase.build'


def _common_kwargs(kwargs: _NativeOptions) -> _NativeOptions:
    options: _NativeOptions = {**kwargs}
    options["implementation"] = IMPLEMENTATION
    options["branch"] = BRANCH
    options["program_recipe"] = PROGRAM_RECIPE
    options["source_host_dispatch"] = True
    return options


def _validate_retained(retained_kv_rows: int) -> None:
    if (type(retained_kv_rows) is not int
            or not 0 <= retained_kv_rows <= paged_mla_membase.KEY_TILE):
        raise ModelingError('paged_mla_arch22_retained_rows_must_fit_source_s2_tile')


def _validate_declaration_geometry(geometry: _Geometry) -> None:
    paged_mla_membase.validate_domain(
        geometry['contexts'],
        geometry['physical_heads'],
        page_size=geometry['page_size'],
        retained_kv_rows=geometry['retained_kv_rows'],
    )


def native_contract(**kwargs: Unpack[_NativeOptions]) -> ProgramFragment:
    """Derive the source host partition when ``dispatch=None``."""
    _validate_retained(kwargs.get('retained_kv_rows', 0))
    geometry = family_paged_mla.native_geometry(
        views=kwargs['views'], plan=kwargs['plan'],
        parallel=kwargs['parallel'], runtime=kwargs['runtime'],
        padded_tokens=kwargs.get('padded_tokens'),
        kv_splits=kwargs.get('kv_splits', 1),
        native_query_capacity=kwargs.get('native_query_capacity'),
        dispatch=kwargs.get('dispatch'), source_host_dispatch=True,
        retained_kv_rows=kwargs.get('retained_kv_rows', 0))
    _validate_declaration_geometry(geometry)
    return family_paged_mla.native_contract(**_common_kwargs(kwargs))


def validate(
    *, dispatch: _Dispatch = None, retained_kv_rows: int = 0,
    native_query_capacity: int | None = None, **kwargs: Unpack[_ValidationOptions],
) -> None:
    family_paged_mla.validate(dispatch=dispatch,
                              native_query_capacity=native_query_capacity, **kwargs)
    _validate_retained(retained_kv_rows)
    views = kwargs['views']
    plan = kwargs['plan']
    parallel = kwargs['parallel']
    logical = plan.num_heads // parallel.tp
    physical = 1 << (logical - 1).bit_length()
    paged_mla_membase.validate_domain(
        tuple(view.context for view in views), physical,
        retained_kv_rows=retained_kv_rows)


def lower_attention_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    model: ModelSpec, quant: QuantSpec, padded_tokens: int | None = None, dispatch: _Dispatch = None,
    retained_kv_rows: int = 0, native_query_capacity: int | None = None,
    **kwargs: Unpack[_LoweringOptions],
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA split-core paged MLA attention ``LogicalOpNode``s."""
    _validate_retained(retained_kv_rows)
    raw_splits = kwargs.get("kv_splits")
    kv_splits = 1 if raw_splits is None else raw_splits
    geometry = family_paged_mla.native_geometry(
        views=kwargs['views'], plan=kwargs['plan'],
        parallel=kwargs['runtime'].parallel, runtime=kwargs['runtime'],
        padded_tokens=padded_tokens, kv_splits=kv_splits,
        native_query_capacity=native_query_capacity, dispatch=dispatch,
        source_host_dispatch=True, retained_kv_rows=retained_kv_rows)
    _validate_declaration_geometry(geometry)
    return family_paged_mla.lower_attention_logical(
        prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase,
        model=model, quant=quant, padded_tokens=padded_tokens, dispatch=dispatch,
        native_query_capacity=native_query_capacity,
        retained_kv_rows=retained_kv_rows,
        implementation=IMPLEMENTATION, branch=BRANCH,
        program_recipe=PROGRAM_RECIPE, source_host_dispatch=True, **kwargs)
