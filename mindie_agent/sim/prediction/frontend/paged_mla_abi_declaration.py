# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Describe paged MLA semantic and physical ABI ports."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict, TypeVar

import mindie_agent.sim.prediction.frontend.paged_mla_source_contract as paged_mla
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
from mindie_agent.sim.ir.op_domain_contracts import FragmentRequestSpans, FragmentSemantics, IntSpan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import FLASH_ABI
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.invocation import Occurrence
from mindie_agent.sim.schema.operators import (
    FieldDisposition,
    ProgramFragment,
    SemanticRef,
    StateEffect,
    WorkSet,
)
from mindie_agent.sim.schema.subgraphs import EventPortSpec, PortSet, StatePortSpec, TensorPortSpec

if TYPE_CHECKING:
    from typing_extensions import ReadOnly

    from mindie_agent.sim.prediction.frontend.paged_mla_source_contract import (
        _CallMetadata,
        _Dispatch,
        _NativeAbi,
        _NativeMetadata,
        _WireValue,
    )
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.workload import RequestView


    class _Geometry(TypedDict):
        active_sequence_count: int
        native_query_capacity: int
        logical_heads: int
        physical_heads: int
        contexts: tuple[int, ...]
        kv_lengths: tuple[int, ...]
        position_ranges: tuple[tuple[int, int], ...]
        page_size: int
        page_counts: tuple[int, ...]
        page_entries: int
        kv_split_source: str
        effective_kv_splits: tuple[int, ...] | None
        retained_kv_rows: int
        retained_kv_layout: str | None
        retained_kv_capacity_owner: str | None

    class _Operands(TypedDict):
        latent_width: int
        rope_width: int
        query_dtype: str
        cache_dtype: str
        output_dtype: str
        query_layout: str
        cache_layout: str
        output_layout: str
        quant_scales: None
        attention_scale: float | None
        attention_scale_source: str

    class _Declaration(TypedDict):
        geometry: ReadOnly[_Geometry]
        operands: _Operands
        aclnn_symbol: str
        implementation: str
        native_kind: str
        branch: str
        program_recipe: str
        metadata: _NativeMetadata
        dispatch: _Dispatch
        retained_kv_rows: int
        kv_owner: str
        kv_owner_source: str
        kv_version: int | str | None
        kv_condition: str
        kv_producer: str
        kv_output: str
        kv_storage: str
        kv_span: tuple[tuple[int, ...], ...]
        request_ids: tuple[str, ...]
        request_rank: int | None
        unresolved_fields: tuple[str, ...]


def _is_flash_contract(declaration: _Declaration, operands: _Operands) -> bool:
    return (
        declaration.get('aclnn_symbol') == FLASH_ABI
        or operands.get('query_layout') == 'TND'
    )


def _fragment_ports(declaration: _Declaration, operands: _Operands) -> PortSet:
    is_flash = _is_flash_contract(declaration, operands)
    tensor_in: tuple[TensorPortSpec, ...]
    event_in: tuple[EventPortSpec, ...]
    if is_flash:
        tensor_in = (
            TensorPortSpec('q', 'in', 'activation', dtype=operands['query_dtype'],
                           layout_kind=operands['query_layout'], scope='layer'),
            TensorPortSpec('kv_cache', 'in', 'latent_kv_cache', dtype=operands['cache_dtype'],
                           layout_kind=operands['cache_layout'], scope='cohort'),
            TensorPortSpec('page_table', 'in', 'index', dtype='int32',
                           layout_kind='flat', scope='cohort'),
            TensorPortSpec('cu_seqlens_q', 'in', 'index', dtype='int32',
                           layout_kind='flat', scope='cohort'),
            TensorPortSpec('cache_seqlens', 'in', 'index', dtype='int32',
                           layout_kind='flat', scope='cohort'),
            TensorPortSpec('tile_scheduler_metadata', 'in', 'index', dtype='int32',
                           layout_kind='flat', scope='cohort'),
        )
        event_in = (
            EventPortSpec('q_ready', 'in', 'ready'),
            EventPortSpec('kv_cache_ready', 'in', 'ready'),
            EventPortSpec('page_table_ready', 'in', 'ready'),
            EventPortSpec('metadata_ready', 'in', 'ready'),
        )
    else:
        tensor_in = (
            TensorPortSpec('q', 'in', 'activation', dtype=operands['query_dtype'],
                           layout_kind=operands['query_layout'], scope='layer'),
            TensorPortSpec('q_rope', 'in', 'activation', dtype=operands['query_dtype'],
                           layout_kind=operands['query_layout'], scope='layer'),
            TensorPortSpec('kv_cache', 'in', 'latent_kv_cache', dtype=operands['cache_dtype'],
                           layout_kind=operands['cache_layout'], scope='cohort'),
            TensorPortSpec('page_table', 'in', 'index', dtype='int32',
                           layout_kind='flat', scope='cohort'),
        )
        event_in = (
            EventPortSpec('q_ready', 'in', 'ready'),
            EventPortSpec('kv_cache_ready', 'in', 'ready'),
            EventPortSpec('page_table_ready', 'in', 'ready'),
        )
    return PortSet(
        tensor_in=tensor_in,
        tensor_out=(
            TensorPortSpec('attention_output', 'out', 'activation', dtype=operands['output_dtype'],
                           layout_kind=operands['output_layout'], scope='layer'),
        ),
        state_in=(
            StatePortSpec('kv_cache_state', 'in', 'paged_latent_kv', scope='cohort',
                          readiness='producer_complete', owner=declaration['kv_owner'] or 'self'),
        ),
        event_in=event_in,
        event_out=(EventPortSpec('done', 'out', 'complete'),),
    )


_T = TypeVar("_T")


def _present(value: _T | None) -> Slot[_T]:
    return Slot.of(value) if value is not None else Slot()


def _state_version(version: int | str | None) -> Slot[int]:
    # StateEffect compares a present version with zero.
    if isinstance(version, str):
        raise TypeError(f"'<' not supported between instances of '{type(version).__name__}' and 'int'")
    return Slot.of(version) if version is not None else Slot()


def _fragment(
    declaration: _Declaration, *, views: Sequence[RequestView], plan: LayerPlan,
    occurrence: Occurrence | None = None,
) -> ProgramFragment:
    if occurrence is not None and not isinstance(occurrence, Occurrence):
        raise ModelingError('paged_mla_native_occurrence_invalid')
    geometry = declaration['geometry']
    operands = declaration['operands']
    is_flash = _is_flash_contract(declaration, operands)
    caller = declaration.get("metadata")
    caller_view = caller.get("attention_tensor_view") if caller is not None else None
    output_alias = caller_view.get("output_alias") if caller_view is not None else None
    if output_alias is None:
        output_alias = "NBSD[:logical_heads]; leading-head contiguous slice; no copy"
    if not isinstance(output_alias, str):
        raise ModelingError("operator_text_expected:output_alias")
    active = geometry['active_sequence_count']
    capacity = geometry['native_query_capacity']
    logical = geometry['logical_heads']
    physical = geometry['physical_heads']
    field_effects = [
        FieldDisposition('q.dtype', 'preserve'),
        FieldDisposition('q.layout', 'consume',
                         source='native query layout view'),
    ]
    if is_flash:
        field_effects.extend((
            FieldDisposition(
                'cu_seqlens_q.dtype', 'consume',
                source='request view query lengths',
            ),
            FieldDisposition(
                'cache_seqlens.dtype', 'consume',
                source='request view kv lengths',
            ),
            FieldDisposition(
                'tile_scheduler_metadata.dtype', 'consume',
                source='flash_mla_metadata_kernel',
            ),
        ))
    else:
        field_effects.append(FieldDisposition('q_rope.dtype', 'preserve'))
    field_effects.extend((
        FieldDisposition('kv_cache.dtype', 'preserve'),
        FieldDisposition('kv_cache.state_version', 'consume',
                         source='runtime cache request state'),
        FieldDisposition('kv_cache.page_size', 'consume',
                         source='runtime.kv_block_size'),
        FieldDisposition('position', 'consume',
                         source='request view context and query range'),
        FieldDisposition('scale', 'preserve',
                         source=operands['attention_scale_source']),
        FieldDisposition('quant_scales', 'preserve',
                         source='bf16 cache: no quant scales'),
        FieldDisposition('output.alias', 'consume',
                         source='leading logical heads view; no copy'),
    ))
    dispatch = declaration['dispatch']
    return ProgramFragment(
        'paged_mla_decode',
        occurrence=Slot.of(occurrence) if occurrence is not None else Slot(),
        semantic_refs=(SemanticRef('subgraph', 'mla_attention', role='mla_decode'),),
        semantics=FragmentSemantics(
            native_kind=Slot.of(SymbolName(declaration.get('native_kind') or 'FusedInferAttentionScore')),
            implementation=Slot.of(declaration['implementation']),
            program_recipe=Slot.of(declaration['program_recipe']),
            branch=Slot.of(op_enums.parse_mla_branch(declaration['branch'])),
            dispatch=_present(dispatch if isinstance(dispatch, str) else declaration['implementation'] if dispatch else None),
            output_alias=Slot.of(PortName(output_alias)),
            kv_output=Slot.of(PortName(declaration['kv_output'])),
            kv_span=tuple(FragmentRequestSpans(positions=row) for row in declaration['kv_span']),
            retained_kv_rows=Slot.of(declaration['retained_kv_rows']),
            retained_kv_layout=_present(geometry['retained_kv_layout']).map(op_enums.parse_retained_kv_layout),
            retained_kv_capacity_owner=_present(geometry['retained_kv_capacity_owner']).map(op_enums.parse_kv_capacity_owner),
            dtype=Slot.of(DTypeCode(operands['query_dtype'])),
            query_dtype=Slot.of(DTypeCode(operands['query_dtype'])),
            cache_dtype=Slot.of(DTypeCode(operands['cache_dtype'])),
            output_dtype=Slot.of(DTypeCode(operands['output_dtype'])),
            query_layout=Slot.of(op_enums.parse_tensor_layout(operands['query_layout'])),
            output_layout=Slot.of(op_enums.parse_tensor_layout(operands['output_layout'])),
            cache_layout=Slot.of(op_enums.parse_tensor_layout(operands['cache_layout'])),
            latent_width=Slot.of(operands['latent_width']),
            rope_width=Slot.of(operands['rope_width']),
            logical_heads=Slot.of(logical),
            physical_heads=Slot.of(physical),
            contexts=geometry['contexts'],
            kv_lengths=geometry['kv_lengths'],
            position_ranges=tuple(IntSpan(start, stop) for start, stop in geometry['position_ranges']),
            active_sequence_count=Slot.of(active),
            native_query_capacity=Slot.of(capacity),
            inactive_sequence_kv_length=Slot.of(0),
            page_size=Slot.of(geometry['page_size']),
            page_counts=geometry['page_counts'],
            page_entries=Slot.of(geometry['page_entries']),
            page_table_dtype=Slot.of(DTypeCode.INT32),
            kv_split_source=Slot.of(op_enums.parse_kv_split_source(geometry['kv_split_source'])),
            effective_kv_splits=_present(geometry['effective_kv_splits']),
            attention_scale=_present(operands['attention_scale']),
            kv_owner=Slot.of(declaration['kv_owner'] or 'self'),
            kv_owner_source=Slot.of(op_enums.parse_kv_owner_source(declaration['kv_owner_source'])),
            kv_version=_present(declaration['kv_version']),
            kv_condition=Slot.of(op_enums.parse_kv_condition(declaration['kv_condition'])),
            kv_producer=Slot.of(declaration['kv_producer']),
            kv_storage=Slot.of(op_enums.parse_kv_storage(declaration['kv_storage'])),
            kv_request_ids=declaration['request_ids'],
            kv_request_rank=_present(declaration['request_rank']),
            unresolved_fields=declaration['unresolved_fields'],
        ),
        ports=_fragment_ports(declaration, operands),
        work=WorkSet(),
        state_effects=(
            StateEffect('kv_cache', 'read', version=_state_version(declaration['kv_version']),
                        condition=declaration['kv_condition']),
        ),
        field_effects=tuple(field_effects),
        notes=('work supplied by selected recipe plan; no duplicate timing',
               'ports and semantics are executable-contract declarations',
               'dispatch and retained KV are implementation options'),
    )


_FIA_OUTPUT_ALIAS = 'NBSD[:logical_heads]; leading-head slice; no copy'


_FIA_OUTPUT_VIEW = 'NBSD[:logical_heads]; leading-head contiguous slice; no copy'


_FLASH_OUTPUT_ALIAS = 'TND[:, :logical_heads, :512]; fused TND slice; no copy'


_FLASH_OUTPUT_VIEW = 'TND[:, :logical_heads, :512]; fused TND contiguous slice; no copy'


def build_declaration_metadata(
    *, geometry: _Geometry, operands: _Operands, abi: _NativeAbi, kv_splits: int,
    dispatch: _Dispatch, is_arch22: bool, host_dispatch: str, implementation: str,
    program_recipe: str, logical: int, physical: int, active: int, capacity: int,
    kv_owner: str, owner_source: str, kv_version: int | str | None, kv_condition: str,
    kv_producer: str, kv_output: str, kv_storage: str, spans: tuple[tuple[int, ...], ...],
    request_ids: tuple[str, ...], request_rank: int | None,
) -> _CallMetadata:
    is_flash = abi['aclnn_symbol'] == FLASH_ABI
    key_tile = paged_mla.FLASH_KEY_TILE if is_flash else paged_mla.KEY_TILE
    output_alias = _FLASH_OUTPUT_ALIAS if is_flash else _FIA_OUTPUT_ALIAS
    output_view = _FLASH_OUTPUT_VIEW if is_flash else _FIA_OUTPUT_VIEW
    geometry_meta: dict[str, _WireValue] = {
        'contexts': geometry['contexts'], 'kv_lengths': geometry['kv_lengths'],
        'position_ranges': geometry['position_ranges'], 'heads': physical,
        'logical_heads': logical, 'kv_splits': kv_splits,
        'kv_split_source': geometry['kv_split_source'],
        'effective_kv_splits': geometry['effective_kv_splits'],
        'page_size': geometry['page_size'], 'page_counts': geometry['page_counts'],
        'dispatch': dispatch, 'retained_kv_rows': geometry['retained_kv_rows'],
        'retained_kv_layout': geometry['retained_kv_layout'],
        'retained_kv_capacity_owner': geometry['retained_kv_capacity_owner'],
        'active_sequence_count': active, 'native_query_capacity': capacity,
        'inactive_sequence_kv_length': 0,
        'native_abi': abi['aclnn_symbol'],
        'key_tile': key_tile,
    }
    if is_arch22:
        geometry_meta.pop('kv_splits', None)
    tensor_view: dict[str, _WireValue] = {
        'kind': 'paged_latent', 'active_query_shape': abi['active_query_shape'],
        'query_shape': abi['query_storage_shape'], 'query_rope_shape': abi['query_rope_shape'],
        'output_shape': abi['output_shape'], 'query_dtype': operands['query_dtype'],
        'cache_dtype': operands['cache_dtype'], 'output_dtype': operands['output_dtype'],
        'cache_head_shape': abi['cache_head_shape'], 'rope_cache_head_shape': abi['rope_cache_head_shape'],
        'contexts': geometry['contexts'], 'kv_lengths': geometry['kv_lengths'],
        'position_ranges': geometry['position_ranges'], 'active_sequence_count': active,
        'native_query_capacity': capacity, 'inactive_sequence_kv_length': 0,
        'page_size': geometry['page_size'], 'page_counts': geometry['page_counts'],
        'page_entries': geometry['page_entries'], 'page_table_dtype': 'int32',
        'kv_split_source': geometry['kv_split_source'],
        'effective_kv_splits': geometry['effective_kv_splits'],
        'retained_kv_rows': geometry['retained_kv_rows'],
        'retained_kv_layout': geometry['retained_kv_layout'],
        'retained_kv_capacity_owner': geometry['retained_kv_capacity_owner'],
        'quant_scales': operands['quant_scales'], 'attention_scale': operands['attention_scale'],
        'attention_scale_source': operands['attention_scale_source'],
        'kv_owner': kv_owner, 'kv_owner_source': owner_source, 'kv_version': kv_version,
        'kv_condition': kv_condition, 'kv_producer': kv_producer, 'kv_output': kv_output,
        'kv_storage': kv_storage, 'kv_span': spans, 'kv_request_ids': request_ids,
        'kv_request_rank': request_rank,
        'output_alias': output_alias,
    }
    binding: dict[str, _WireValue] = {
        'selector': 'paged_mla_attention', 'implementation': implementation,
        'program_recipe': program_recipe, 'capture_dispatch': 'not_established',
        'call_boundary': 'one_native_kernel_for_independent_single_query_sequences',
    }
    if is_arch22:
        binding['host_dispatch'] = host_dispatch
    return {
        'paged_mla_geometry': geometry_meta, 'native_attention_abi': abi,
        'implementation_binding': binding, 'attention_tensor_view': tensor_view,
        'mla_head_contract': {'logical_heads': logical, 'physical_heads': physical},
        'native_state_access': {
            'target': 'kv_cache', 'action': 'read', 'owner': kv_owner,
            'owner_source': owner_source, 'version': kv_version, 'condition': kv_condition,
            'producer': kv_producer, 'output': kv_output, 'storage': kv_storage,
            'span': spans, 'request_ids': request_ids, 'request_rank': request_rank,
            'representation': 'paged_latent_kv', 'readiness': 'producer_complete',
        },
        'output_view': output_view,
    }


def build_native_attention_abi(
    *, native_kind: str, selected_abi: str, native_entry: str, branch: str,
    implementation: str, program_recipe: str, operands: _Operands, geometry: _Geometry,
    active: int, capacity: int, logical: int, physical: int, kv_owner: str, owner_source: str,
    kv_version: int | str | None, kv_condition: str, kv_producer: str, kv_output: str,
    kv_storage: str, spans: tuple[tuple[int, ...], ...], request_ids: tuple[str, ...],
    request_rank: int | None,
) -> _NativeAbi:
    is_flash = selected_abi == FLASH_ABI
    qk_width = operands['latent_width'] + operands['rope_width']
    active_query_shape: tuple[int, ...]
    query_storage_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    query_rope_shape: tuple[int, ...] | None
    rope_cache_head_shape: tuple[int, ...] | None
    if is_flash:
        active_query_shape = (active, physical, qk_width)
        query_storage_shape = (capacity, physical, qk_width)
        query_rope_shape = None
        output_shape = (capacity, physical, operands['latent_width'])
        cache_head_shape = (1, qk_width)
        rope_cache_head_shape = None
    else:
        active_query_shape = (active, physical, 1, operands['latent_width'])
        query_storage_shape = (capacity, physical, 1, operands['latent_width'])
        query_rope_shape = (capacity, physical, 1, operands['rope_width'])
        output_shape = (physical, capacity, 1, operands['latent_width'])
        cache_head_shape = (1, operands['latent_width'])
        rope_cache_head_shape = (1, operands['rope_width'])
    return {
        'call': native_kind, 'aclnn_symbol': selected_abi, 'entry': native_entry,
        'branch': branch, 'implementation': implementation, 'program_recipe': program_recipe,
        'query_layout': operands['query_layout'], 'output_layout': operands['output_layout'],
        'cache_layout': operands['cache_layout'], 'query_dtype': operands['query_dtype'],
        'cache_dtype': operands['cache_dtype'], 'output_dtype': operands['output_dtype'],
        'dtype': operands['query_dtype'],
        'active_query_shape': active_query_shape,
        'query_storage_shape': query_storage_shape,
        'query_rope_shape': query_rope_shape,
        'output_shape': output_shape,
        'cache_head_shape': cache_head_shape,
        'rope_cache_head_shape': rope_cache_head_shape,
        'latent_width': operands['latent_width'], 'rope_width': operands['rope_width'],
        'page_size': geometry['page_size'], 'page_table_dtype': 'int32',
        'page_entries': geometry['page_entries'], 'position_ranges': geometry['position_ranges'],
        'kv_lengths': geometry['kv_lengths'], 'kv_split_source': geometry['kv_split_source'],
        'effective_kv_splits': geometry['effective_kv_splits'],
        'retained_kv_rows': geometry['retained_kv_rows'],
        'retained_kv_layout': geometry['retained_kv_layout'],
        'retained_kv_capacity_owner': geometry['retained_kv_capacity_owner'],
        'inactive_sequence_kv_length': 0, 'quant_scales': operands['quant_scales'],
        'attention_scale': operands['attention_scale'],
        'attention_scale_source': operands['attention_scale_source'],
        'active_sequence_count': active, 'native_query_capacity': capacity,
        'logical_heads': logical, 'physical_heads': physical,
        'kv_owner': kv_owner, 'kv_owner_source': owner_source, 'kv_version': kv_version,
        'kv_condition': kv_condition, 'kv_producer': kv_producer, 'kv_output': kv_output,
        'kv_storage': kv_storage, 'kv_span': spans, 'kv_request_ids': request_ids,
        'kv_request_rank': request_rank,
    }
