# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit paged MLA attention calls and declare their ABI operands."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypedDict, TypeGuard

import mindie_agent.sim.prediction.frontend.paged_mla_source_contract as paged_mla
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    FragmentRequestSpans,
    IntSpan,
    NativeCallDeclaration,
    NativeSelection,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.paged_mla_abi_declaration import (
    _fragment,
    build_declaration_metadata,
    build_native_attention_abi,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    ABI_PUBLIC_IDENTITY,
    FIA_ABI,
    FLASH_ABI,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.paged_mla_source_contract import (
        _Dispatch,
        _NativeMetadata,
        _WireValue,
    )
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.invocation import Occurrence
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec, ProgramFragment
    from mindie_agent.sim.schema.parallel import ParallelSpec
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
        kv_splits: int
        kv_split_source: str
        effective_kv_splits: tuple[int, ...] | None
        dispatch: _Dispatch
        retained_kv_rows: int
        retained_kv_layout: str | None
        retained_kv_capacity_owner: str | None
        inactive_sequence_kv_length: int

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
        geometry: _Geometry
        operands: _Operands
        implementation: str
        native_kind: str
        aclnn_symbol: str
        native_entry: str
        source: DeclarationSource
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
        metadata_producer: str
        unresolved_fields: tuple[str, ...]


    class _NativeFragment(Protocol):
        def __call__(
            self, declaration: _Declaration, /, *, views: Sequence[RequestView],
            plan: LayerPlan, occurrence: Occurrence | None,
        ) -> ProgramFragment: ...

    class _PagedMlaBuilder(Protocol):
        @property
        def model(self) -> ModelSpec: ...

        @property
        def quant(self) -> QuantSpec: ...

        @property
        def ops(self) -> list[OpSpec]: ...

        def work(
            self, name: str, deps: Iterable[str | None], shape: tuple[int, ...], /, *,
            flops: float = ..., vector: float = ..., read: float = ..., write: float = ...,
            hbm_read: float | None = ..., family: str = ..., dtype: str = ...,
            ports: OpPortContract = ..., execution: OpExecutionContract = ...,
        ) -> str: ...


IMPLEMENTATION = paged_mla.IMPLEMENTATION


PAGE_TILE = paged_mla.KEY_TILE


_ARCH35_BRANCH = 'arch35_bf16_noquant_mla'


_ARCH35_RECIPE = 'mindie_agent.sim.prediction.paged_mla.build'


_LATENT_WIDTH = 512


_ROPE_WIDTH = 64


_FIA_LAYOUTS = ('BNSD', 'PA_BSND', 'NBSD')


_FLASH_QUERY_LAYOUT = 'TND'


_FLASH_OUTPUT_LAYOUT = 'TND'


_FLASH_CACHE_LAYOUTS = frozenset({'PA_BBND'})


_ARCH22_SOURCE: dict[str, str | dict[str, str]] = {
    'repository': 'cann/ops-transformer',
    'revision': '2d3f4f6db0231ac2e9e487cf62e94f6e173eb946',
    'relative_path': 'attention/fused_infer_attention_score/op_kernel/arch22/fia_kernel_nonquant_mla.h',
    'source_sha256': '47c22ec83a6e771df0185add46c91c4404ce87ad7feee1f9666a129190231e92',
}


def _active_views(
    views: Iterable[RequestView],
) -> tuple[RequestView, ...]:
    views = tuple(views)
    if not views:
        raise ModelingError('paged_mla_requires_active_decode_sequence')
    for view in views:
        if view.phase != 'decode' or view.q_len != 1:
            raise ModelingError('paged_mla_requires_single_token_decode_views')
        if view.padding:
            raise ModelingError('paged_mla_rejects_padding_view_as_active_request')
        if view.draft_proposal_tokens:
            raise ModelingError(
                'paged_mla_does_not_declare_speculative_draft_token_views')
        if type(view.context) is not int or view.context < 0:
            raise ModelingError('paged_mla_requires_nonnegative_integer_context')
    return views


def _capacity(
    *, active: int, padded_tokens: int | None, native_query_capacity: int | None,
) -> int:
    if padded_tokens is not None and (
            type(padded_tokens) is not int or padded_tokens < active):
        raise ModelingError('paged_mla_padded_tokens_below_active_sequences')
    capacity = active if padded_tokens is None else padded_tokens
    if native_query_capacity is not None:
        if (type(native_query_capacity) is not int
                or native_query_capacity < active):
            raise ModelingError(
                'paged_mla_native_query_capacity_below_active_sequences')
        capacity = native_query_capacity
    return capacity


def _retained_rows(
    retained_kv_rows: int,
) -> int:
    if (type(retained_kv_rows) is not int or isinstance(retained_kv_rows, bool)
            or retained_kv_rows < 0):
        raise ModelingError('paged_mla_retained_kv_rows_requires_nonnegative_int')
    return retained_kv_rows


def _validate_branch(
    plan: LayerPlan, parallel: ParallelSpec,
) -> None:
    """The selected dense paged-MLA branch's semantic applicability."""
    if (parallel.cp != 1 or plan.mla_variant != 'latent_mla'
            or plan.cache_kind != 'dense' or plan.index_topk
            or plan.window or plan.noncausal_attention):
        raise ModelingError(
            'paged_mla_requires_q1_bf16_dense_latent512_rope64')


def native_geometry(
    *, views: Iterable[RequestView], plan: LayerPlan, parallel: ParallelSpec,
    runtime: Software | None, padded_tokens: int | None = None, kv_splits: int = 1,
    native_query_capacity: int | None = None, dispatch: _Dispatch = None,
    source_host_dispatch: bool = False, retained_kv_rows: int = 0, key_tile: int = PAGE_TILE,
) -> _Geometry:
    """Return active rows, bucket capacity and physical page geometry.

    The values are declarations consumed by the native binding and by tests.
    They do not add work: the selected recipe derives work from ``contexts``.
    ``retained_kv_rows`` is preserved as an implementation option; its bytes,
    capacity and lifetime are computed only by the selected arch22 recipe.
    """
    _validate_branch(plan, parallel)
    views = _active_views(views)
    active = len(views)
    if type(kv_splits) is not int or kv_splits < 1:
        raise ModelingError('paged_mla_requires_positive_declared_split_count')
    if plan.num_heads <= 0 or plan.num_heads % parallel.tp:
        raise ModelingError('paged_mla_requires_integral_local_heads')
    logical = plan.num_heads // parallel.tp
    physical = 1 << (logical - 1).bit_length()
    capacity = _capacity(active=active, padded_tokens=padded_tokens,
                         native_query_capacity=native_query_capacity)
    page = (runtime.kv_block_size if runtime is not None else None)
    if type(page) is not int or page < 1:
        raise ModelingError('paged_mla_requires_positive_kv_block_size')
    retained = _retained_rows(retained_kv_rows)
    contexts = tuple(view.context for view in views)
    kv_lengths = tuple(view.kv_len for view in views)
    page_counts = tuple((length + page - 1) // page for length in kv_lengths)
    # A selected physical program has one split authority. Declared ``kv_splits``
    # is authoritative only on the dispatch-free, non-source-host path; source
    # SplitCore assigns its own segments and explicit dispatch carries an oracle.
    if dispatch is None and not source_host_dispatch:
        split_source = 'declared_kv_splits'
        effective_splits = tuple(
            min(kv_splits, (length + key_tile - 1) // key_tile)
            for length in kv_lengths)
    else:
        split_source = ('explicit_dispatch' if isinstance(dispatch, dict)
                        else 'source_host_dispatch')
        effective_splits = None
    return {
        'active_sequence_count': active,
        'native_query_capacity': capacity,
        'logical_heads': logical,
        'physical_heads': physical,
        'contexts': contexts,
        'kv_lengths': kv_lengths,
        'position_ranges': tuple((view.context, view.context + view.q_len)
                                 for view in views),
        'page_size': page,
        'page_counts': page_counts,
        'page_entries': sum(page_counts),
        'kv_splits': kv_splits,
        'kv_split_source': split_source,
        'effective_kv_splits': effective_splits,
        'dispatch': dispatch,
        'retained_kv_rows': retained,
        'retained_kv_layout': ('source_s2_tile_adjacent_generations'
                               if retained else None),
        'retained_kv_capacity_owner': ('per_active_aic_owner'
                                       if retained else None),
        'inactive_sequence_kv_length': 0,
    }


def _is_flash_layout(
    query_layout: str, cache_layout: str, output_layout: str,
) -> bool:
    return (
        query_layout == _FLASH_QUERY_LAYOUT
        and output_layout == _FLASH_OUTPUT_LAYOUT
        and cache_layout in _FLASH_CACHE_LAYOUTS
    )


def _declared_operands(
    *, plan: LayerPlan, query_dtype: str = 'bf16', cache_dtype: str = 'bf16',
    output_dtype: str | None = None, query_layout: str = 'BNSD', cache_layout: str = 'PA_BSND',
    output_layout: str = 'NBSD', quant_scales: _WireValue = None,
    attention_scale: float | None = None, attention_scale_source: str = 'unresolved',
) -> _Operands:
    latent = int(plan.kv_lora_rank)
    rope = int(plan.qk_rope_head_dim)
    if (latent, rope) != (_LATENT_WIDTH, _ROPE_WIDTH):
        raise ModelingError(
            f'paged_mla_selected_branch_requires_latent512_rope64:{latent}:{rope}')
    output_dtype = output_dtype or query_dtype
    if (query_dtype, cache_dtype, output_dtype) != ('bf16', 'bf16', 'bf16'):
        raise ModelingError(
            'paged_mla_selected_bf16_branch_requires_bf16:'
            f'{query_dtype}:{cache_dtype}:{output_dtype}')
    is_fia = (query_layout, cache_layout, output_layout) == _FIA_LAYOUTS
    is_flash = _is_flash_layout(query_layout, cache_layout, output_layout)
    if not (is_fia or is_flash):
        raise ModelingError(
            'paged_mla_selected_branch_layout_mismatch:'
            f'{query_layout}:{cache_layout}:{output_layout}')
    if quant_scales is not None:
        raise ModelingError('paged_mla_selected_bf16_branch_rejects_quant_scales')
    if attention_scale is not None and (
            isinstance(attention_scale, bool)
            or not isinstance(attention_scale, (int, float))):
        raise ModelingError('paged_mla_attention_scale_requires_number_or_none')
    return {
        'latent_width': latent, 'rope_width': rope,
        'query_dtype': query_dtype, 'cache_dtype': cache_dtype,
        'output_dtype': output_dtype, 'query_layout': query_layout,
        'cache_layout': cache_layout, 'output_layout': output_layout,
        'quant_scales': None, 'attention_scale': attention_scale,
        'attention_scale_source': attention_scale_source,
    }


def _declaration(
    *, views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec,
    runtime: Software | None, padded_tokens: int | None = None, kv_splits: int = 1,
    native_query_capacity: int | None = None, dispatch: _Dispatch = None,
    source_host_dispatch: bool = False, retained_kv_rows: int = 0,
    implementation: str = IMPLEMENTATION, branch: str = _ARCH35_BRANCH,
    program_recipe: str = _ARCH35_RECIPE, query_dtype: str = 'bf16', cache_dtype: str = 'bf16',
    output_dtype: str | None = None, query_layout: str = 'BNSD', cache_layout: str = 'PA_BSND',
    output_layout: str = 'NBSD', quant_scales: _WireValue = None,
    attention_scale: float | None = None, attention_scale_source: str = 'unresolved',
    kv_owner: str = '', kv_version: int | str | None = None,
    kv_condition: str = 'active_contexts_only', kv_producer: str = '',
    kv_output: str = 'kv_cache', kv_storage: str = 'paged_latent_kv',
    kv_span: Iterable[Iterable[int]] | None = None, request_rank: int | None = None,
    metadata_producer: str = '',
) -> _Declaration:
    """Normalize the one declaration consumed by graph and bare-native entries."""
    if isinstance(retained_kv_rows, bool) or type(retained_kv_rows) is not int:
        raise ModelingError('paged_mla_retained_kv_rows_requires_nonnegative_int')
    if retained_kv_rows and implementation == IMPLEMENTATION:
        raise ModelingError('paged_mla_arch35_retained_kv_not_supported')
    operands = _declared_operands(
        plan=plan, query_dtype=query_dtype, cache_dtype=cache_dtype,
        output_dtype=output_dtype, query_layout=query_layout,
        cache_layout=cache_layout, output_layout=output_layout,
        quant_scales=quant_scales, attention_scale=attention_scale,
        attention_scale_source=attention_scale_source)
    is_arch22 = implementation != IMPLEMENTATION
    is_flash = operands['query_layout'] == _FLASH_QUERY_LAYOUT
    if is_arch22 and is_flash:
        raise ModelingError('paged_mla_flash_mla_requires_arch35')
    selected_abi = FLASH_ABI if is_flash else FIA_ABI
    key_tile = paged_mla.FLASH_KEY_TILE if is_flash else paged_mla.KEY_TILE
    geometry = native_geometry(
        views=views, plan=plan, parallel=parallel, runtime=runtime,
        padded_tokens=padded_tokens, kv_splits=kv_splits, dispatch=dispatch,
        native_query_capacity=native_query_capacity,
        source_host_dispatch=source_host_dispatch,
        retained_kv_rows=retained_kv_rows,
        key_tile=key_tile)
    active, capacity = geometry['active_sequence_count'], geometry['native_query_capacity']
    logical, physical = geometry['logical_heads'], geometry['physical_heads']
    host_dispatch = (
        'source_common_SplitCore_q1_geometry' if dispatch is None
        else 'declared_common_SplitCore_endpoints')
    owner_source = 'explicit' if kv_owner else 'default_self'
    if kv_producer and not kv_owner:
        raise ModelingError('paged_mla_state_producer_requires_owner')
    kv_owner = kv_owner or 'self'
    request_ids = tuple(view.request_id for view in views)
    spans = (tuple(tuple(item) for item in kv_span) if kv_span is not None
             else tuple((0, length) for length in geometry['kv_lengths']))
    unresolved = ['native_binary_identity', 'actual_split_segments_before_plan',
                  'kv_state_version_before_invocation']
    if not kv_producer:
        unresolved.append('kv_producer_output_unresolved')
    if request_rank is None:
        unresolved.append('kv_request_rank_unresolved')
    if operands['attention_scale'] is None:
        unresolved.append('attention_scale_source_unresolved')
    if is_flash and not metadata_producer:
        unresolved.append('tile_scheduler_metadata_producer_unresolved')
    native_kind, native_entry, native_ns = ABI_PUBLIC_IDENTITY[selected_abi]
    source_rec = (
        paged_mla.FLASH_SOURCE if is_flash
        else (_ARCH22_SOURCE if is_arch22 else paged_mla.SOURCE)
    )
    source_path = str(source_rec.get('relative_path') or source_rec.get('cube') or '')
    source_sha = str(source_rec.get('source_sha256') or '')
    abi = build_native_attention_abi(
        native_kind=native_kind, selected_abi=selected_abi, native_entry=native_entry,
        branch=branch, implementation=implementation, program_recipe=program_recipe,
        operands=operands, geometry=geometry, active=active, capacity=capacity,
        logical=logical, physical=physical, kv_owner=kv_owner, owner_source=owner_source,
        kv_version=kv_version, kv_condition=kv_condition, kv_producer=kv_producer,
        kv_output=kv_output, kv_storage=kv_storage, spans=spans,
        request_ids=request_ids, request_rank=request_rank)
    declaration_fields = build_declaration_metadata(
        geometry=geometry, operands=operands, abi=abi, kv_splits=kv_splits,
        dispatch=dispatch, is_arch22=is_arch22, host_dispatch=host_dispatch,
        implementation=implementation, program_recipe=program_recipe,
        logical=logical, physical=physical, active=active, capacity=capacity,
        kv_owner=kv_owner, owner_source=owner_source, kv_version=kv_version,
        kv_condition=kv_condition, kv_producer=kv_producer, kv_output=kv_output,
        kv_storage=kv_storage, spans=spans, request_ids=request_ids,
        request_rank=request_rank)
    native_call: dict[str, _WireValue] = {
        'api': {'namespace': native_ns, 'entry': native_entry, 'aclnn_symbol': selected_abi},
        'source': {
            'repository': source_rec.get('repository'), 'revision': source_rec.get('revision'),
            'relative_path': source_path, 'source_sha256': source_sha,
        },
        'kernels': [{
            'name': native_kind, 'role': 'mix', 'source_path': source_path,
            'source_sha256': source_sha, 'evidence': 'source_declared',
        }],
        'execution_core': 'mix',
    }
    native_fields: _NativeMetadata = {
        **declaration_fields,
        'native_kind': native_kind,
        'aclnn_symbol': selected_abi,
        'native_source': source_rec,
        'native_call': native_call,
    }
    return {
        'geometry': geometry, 'operands': operands, 'implementation': implementation,
        'native_kind': native_kind, 'aclnn_symbol': selected_abi, 'native_entry': native_entry,
        'branch': branch, 'program_recipe': program_recipe, 'metadata': native_fields,
        'source': DeclarationSource(
            native_kind, repository=str(source_rec.get('repository') or ''),
            revision=str(source_rec.get('revision') or ''), path=source_path, sha256=source_sha,
        ),
        'dispatch': dispatch, 'retained_kv_rows': geometry['retained_kv_rows'],
        'kv_owner': kv_owner, 'kv_owner_source': owner_source, 'kv_version': kv_version,
        'kv_condition': kv_condition, 'kv_producer': kv_producer, 'kv_output': kv_output,
        'kv_storage': kv_storage, 'kv_span': spans, 'request_ids': request_ids,
        'request_rank': request_rank, 'metadata_producer': metadata_producer,
        'unresolved_fields': tuple(unresolved),
    }


PAGED_MLA_SOFTMAX_OPS_PER_PAIR = 4


def _declaration_work_bounds(
    declaration: _Declaration,
) -> tuple[float, float, float, float, float]:
    """Conservative physical (flops, vector_ops, hbm, mte2, mte3) for L* soundness."""
    geometry = declaration['geometry']
    operands = declaration['operands']
    active = int(geometry['active_sequence_count'])
    logical = int(geometry['logical_heads'])
    latent = int(operands['latent_width'])
    rope = int(operands['rope_width'])
    dqk = latent + rope
    total_kv = sum(int(k) for k in geometry['kv_lengths'])
    retained = min(total_kv, max(0, int(geometry.get('retained_kv_rows', 0) or 0)))
    q_elem = float(dtype_bytes(operands['query_dtype']))
    c_elem = float(dtype_bytes(operands['cache_dtype']))
    o_elem = float(dtype_bytes(operands['output_dtype']))
    flops = float(2 * logical * total_kv * (dqk + latent))
    vector_ops = float(PAGED_MLA_SOFTMAX_OPS_PER_PAIR * logical * total_kv)
    q_bytes = float(active * logical * dqk) * q_elem
    kv_read = float(total_kv * dqk) * c_elem
    kv_hbm = float(max(0, total_kv - retained) * dqk) * c_elem
    o_bytes = float(active * logical * latent) * o_elem
    return flops, vector_ops, q_bytes + kv_hbm + o_bytes, q_bytes + kv_read, o_bytes


def native_contract(
    *, views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec,
    runtime: Software | None, padded_tokens: int | None = None, kv_splits: int = 1,
    native_query_capacity: int | None = None, dispatch: _Dispatch = None,
    source_host_dispatch: bool = False, retained_kv_rows: int = 0,
    implementation: str = IMPLEMENTATION, branch: str = _ARCH35_BRANCH,
    program_recipe: str = _ARCH35_RECIPE, query_dtype: str = 'bf16', cache_dtype: str = 'bf16',
    output_dtype: str | None = None, query_layout: str = 'BNSD', cache_layout: str = 'PA_BSND',
    output_layout: str = 'NBSD', quant_scales: _WireValue = None,
    attention_scale: float | None = None, attention_scale_source: str = 'unresolved',
    kv_owner: str = '', kv_version: int | str | None = None,
    kv_condition: str = 'active_contexts_only', kv_producer: str = '',
    kv_output: str = 'kv_cache', kv_storage: str = 'paged_latent_kv',
    kv_span: Iterable[Iterable[int]] | None = None, request_rank: int | None = None,
    metadata_producer: str = '', occurrence: Occurrence | None = None,
) -> ProgramFragment:
    """Independent typed contract for the selected paged-MLA native call.

    It consumes explicit values and the selected implementation, projects the
    same normalized declaration as graph lowering, and never invents work.
    """
    declaration = _declaration(
        views=views, plan=plan, parallel=parallel, runtime=runtime,
        padded_tokens=padded_tokens, kv_splits=kv_splits, dispatch=dispatch,
        native_query_capacity=native_query_capacity,
        source_host_dispatch=source_host_dispatch,
        retained_kv_rows=retained_kv_rows, implementation=implementation,
        branch=branch, program_recipe=program_recipe,
        query_dtype=query_dtype, cache_dtype=cache_dtype,
        output_dtype=output_dtype, query_layout=query_layout,
        cache_layout=cache_layout, output_layout=output_layout,
        quant_scales=quant_scales, attention_scale=attention_scale,
        attention_scale_source=attention_scale_source, kv_owner=kv_owner,
        kv_version=kv_version, kv_condition=kv_condition,
        kv_producer=kv_producer, kv_output=kv_output,
        kv_storage=kv_storage, kv_span=kv_span,
        request_rank=request_rank, metadata_producer=metadata_producer)
    build_fragment: _NativeFragment = _fragment
    return build_fragment(declaration, views=views, plan=plan, occurrence=occurrence)


def _dispatch_iterable(value: _WireValue) -> TypeGuard[Iterable[_WireValue]]:
    return isinstance(value, Iterable)


def _validate_dispatch(
    dispatch: _Dispatch, *, contexts: Iterable[int], heads: int,
) -> None:
    if isinstance(dispatch, str):
        if dispatch != 'source_split_core_v2':
            raise ModelingError('paged_mla_dispatch_policy_unknown')
        return
    if dispatch is None:
        return
    if not isinstance(dispatch, dict):
        raise ModelingError(
            'paged_mla_dispatch_requires_policy_or_explicit_oracle')
    declared_contexts = dispatch.get('contexts') or ()
    if not _dispatch_iterable(declared_contexts):
        raise TypeError(f"'{type(declared_contexts).__name__}' object is not iterable")
    declared = tuple(declared_contexts)
    if declared and declared != tuple(contexts):
        raise ModelingError(
            'paged_mla_dispatch_contexts_must_match_active_views')
    declared_heads = dispatch.get('heads')
    if declared_heads is not None:
        try:
            if not isinstance(declared_heads, (str, int, float, bytes, bytearray)):
                raise TypeError(
                    "int() argument must be a string, a bytes-like object or a real number, "
                    f"not '{type(declared_heads).__name__}'"
                )
            mismatch = int(declared_heads) != int(heads)
        except (TypeError, ValueError) as exc:
            raise ModelingError(
                'paged_mla_dispatch_heads_must_be_integer') from exc
        if mismatch:
            raise ModelingError(
                'paged_mla_dispatch_heads_must_match_physical_heads')


def validate(
    *, views: Iterable[RequestView], plan: LayerPlan, parallel: ParallelSpec, model: ModelSpec,
    quant: QuantSpec, padded_tokens: int | None, kv_splits: int = 1,
    dispatch: _Dispatch = None, native_query_capacity: int | None = None,
    query_layout: str = 'BNSD', cache_layout: str = 'PA_BSND', output_layout: str = 'NBSD',
) -> None:
    _validate_branch(plan, parallel)
    views = _active_views(views)
    active = len(views)
    _declared_operands(
        plan=plan, query_dtype=model.activation_dtype,
        cache_dtype=quant.kv_dtype, output_dtype=model.activation_dtype,
        query_layout=query_layout, cache_layout=cache_layout,
        output_layout=output_layout)
    if padded_tokens is not None and padded_tokens < active:
        raise ModelingError('paged_mla_requires_q1_bf16_dense_latent512_rope64')
    if type(kv_splits) is not int or kv_splits < 1:
        raise ModelingError('paged_mla_requires_positive_declared_split_count')
    if plan.num_heads <= 0 or plan.num_heads % parallel.tp:
        raise ModelingError('paged_mla_requires_integral_local_heads')
    logical = plan.num_heads // parallel.tp
    physical = 1 << (logical - 1).bit_length()
    _capacity(active=active, padded_tokens=padded_tokens,
              native_query_capacity=native_query_capacity)
    _validate_dispatch(dispatch, contexts=tuple(v.context for v in views),
                       heads=physical)


def lower_attention(
    b: _PagedMlaBuilder, *, views: Sequence[RequestView], plan: LayerPlan, heads: int,
    runtime: Software, query: str, rotary: str | None, store: str,
    head_contract: Mapping[str, int | str] | None = None, padded_tokens: int | None = None,
    kv_splits: int = 1, dispatch: _Dispatch = None, native_query_capacity: int | None = None,
    source_host_dispatch: bool = False, retained_kv_rows: int = 0,
    implementation: str = IMPLEMENTATION, branch: str = _ARCH35_BRANCH,
    program_recipe: str = _ARCH35_RECIPE, query_layout: str = 'BNSD',
    cache_layout: str = 'PA_BSND', output_layout: str = 'NBSD',
    attention_scale: float | None = None, attention_scale_source: str = 'unresolved',
    kv_owner: str = '', kv_version: int | str | None = None,
    kv_condition: str = 'active_contexts_only', kv_producer: str = '',
    kv_output: str = 'kv_cache', kv_storage: str = 'paged_latent_kv',
    kv_span: Iterable[Iterable[int]] | None = None, request_rank: int | None = None,
    metadata_producer: str = '',
) -> str:
    declaration = _declaration(
        views=views, plan=plan, parallel=runtime.parallel, runtime=runtime,
        padded_tokens=padded_tokens, kv_splits=kv_splits, dispatch=dispatch,
        native_query_capacity=native_query_capacity,
        source_host_dispatch=source_host_dispatch,
        retained_kv_rows=retained_kv_rows, implementation=implementation,
        branch=branch, program_recipe=program_recipe,
        query_dtype=b.model.activation_dtype, cache_dtype=b.quant.kv_dtype,
        output_dtype=b.model.activation_dtype, query_layout=query_layout,
        cache_layout=cache_layout, output_layout=output_layout,
        attention_scale=attention_scale,
        attention_scale_source=attention_scale_source, kv_owner=kv_owner,
        kv_version=kv_version, kv_condition=kv_condition,
        kv_producer=kv_producer, kv_output=kv_output,
        kv_storage=kv_storage, kv_span=kv_span,
        request_rank=request_rank, metadata_producer=metadata_producer)
    geometry = declaration['geometry']
    operands = declaration['operands']
    active = geometry['active_sequence_count']
    capacity = geometry['native_query_capacity']
    logical = geometry['logical_heads']
    physical = geometry['physical_heads']
    is_flash = declaration.get('aclnn_symbol') == FLASH_ABI
    declared_heads = int(heads)
    if declared_heads not in (logical, physical):
        raise ModelingError('paged_mla_caller_heads_must_be_logical_or_physical')
    if head_contract is not None and (
            int(head_contract.get('logical_heads', -1)) != logical
            or int(head_contract.get('physical_heads', -1)) != physical):
        raise ModelingError('paged_mla_head_contract_mismatch')
    _validate_dispatch(dispatch, contexts=geometry['contexts'], heads=physical)
    if head_contract is None and physical != declared_heads:
        # Generic prolog has contiguous logical outputs. Only F.pad is needed;
        # the native padded-prolog's strided q_nope copy belongs to its caller.
        byte = dtype_bytes(operands['query_dtype'])
        if is_flash and rotary is None:
            qk_width = operands['latent_width'] + operands['rope_width']
            query = b.work('paged_mla_query_pad_fused', (query,),
                (capacity, physical, qk_width),
                read=capacity*declared_heads*qk_width*byte,
                write=capacity*physical*qk_width*byte, family='copy',
                dtype=operands['query_dtype'],
                ports=OpPortContract(materialization=Slot.of("pad")),
                execution=OpExecutionContract(memory=OpMemoryContract(
                    zero_fill_bytes=Slot.of(capacity * (physical - declared_heads) * qk_width * byte),
                )))
        else:
            packed = []
            for part, producer, width in (
                    ('nope', query, operands['latent_width']),
                    ('rope', rotary, operands['rope_width'])):
                packed.append(b.work('paged_mla_query_pad_' + part, (producer,),
                    (capacity, physical, width),
                    read=capacity*declared_heads*width*byte,
                    write=capacity*physical*width*byte, family='copy',
                    dtype=operands['query_dtype'],
                    ports=OpPortContract(materialization=Slot.of("pad")),
                    execution=OpExecutionContract(memory=OpMemoryContract(
                        zero_fill_bytes=Slot.of(capacity * (physical - declared_heads) * width * byte),
                    ))))
            query, rotary = packed
    if is_flash and rotary is not None:
        # FlashMLA consumes one fused TND-576 query tensor; materialize concat
        # explicitly whenever separate 512-wide latent and 64-wide rotary producers are supplied.
        byte = dtype_bytes(operands['query_dtype'])
        qk_width = operands['latent_width'] + operands['rope_width']
        concat_bytes = capacity * physical * qk_width * byte
        query = b.work(
            'paged_mla_query_concat_tnd', (query, rotary),
            (capacity, physical, qk_width),
            read=concat_bytes, write=concat_bytes, family='copy',
            dtype=operands['query_dtype'],
            ports=OpPortContract(
                materialization=Slot.of("concat"), output_layout=Slot.of(TensorLayoutDeclaration(format="TND")),
            ),
        )
        rotary = None
    flops, vector_ops, hbm_bytes, mte2_bytes, mte3_bytes = _declaration_work_bounds(declaration)
    out_shape = (
        (active, physical, operands['latent_width']) if is_flash
        else (active, physical, 1, operands['latent_width'])
    )
    padded_shape = (
        (capacity, physical, operands['latent_width']) if is_flash
        else (capacity, physical, 1, operands['latent_width'])
    )
    dep_list: list[str | None] = [query]
    if not is_flash or rotary is not None:
        dep_list.append(rotary)
    dep_list.append(store)
    if is_flash and metadata_producer:
        dep_list.append(metadata_producer)
    deps = tuple(dep_list)
    name = b.work('paged_mla_decode', deps, out_shape,
                  flops=flops, vector=vector_ops, read=mte2_bytes,
                  hbm_read=max(0.0, hbm_bytes - mte3_bytes), write=mte3_bytes,
                  family='attention', dtype=operands['query_dtype'])
    abi = SymbolName(declaration["aclnn_symbol"])
    native_name = SymbolName(declaration["native_kind"])
    latent, rope = operands["latent_width"], operands["rope_width"]
    kv_length = sum(geometry["kv_lengths"])
    source = declaration["source"]
    kv_input = TensorGeometry(
        PortName("kv_cache"), dtype=Slot.of(DTypeCode.BF16),
        shape=Slot.of((kv_length, latent + rope)),
        layout=Slot.of(TensorLayoutDeclaration(format=op_enums.parse_tensor_layout(operands["cache_layout"]))),
        producer=Slot.of(NodeId(kv_producer or store)), producer_port=Slot.of(PortName(kv_output)),
        data_version=Slot.of(kv_version) if kv_version is not None else EMPTY_SLOT,
    )
    query_input = TensorGeometry(
        PortName("query"), dtype=Slot.of(DTypeCode.BF16),
        shape=Slot.of((capacity, physical, latent + rope if is_flash else latent)),
        layout=Slot.of(TensorLayoutDeclaration(format=op_enums.parse_tensor_layout(operands["query_layout"]))),
        producer=Slot.of(NodeId(query)),
    )
    inputs: tuple[TensorGeometry, ...] = (query_input, kv_input)
    if rotary is not None:
        inputs += (TensorGeometry(
            PortName("query_rope"), dtype=Slot.of(DTypeCode.BF16),
            shape=Slot.of((capacity, physical, rope)), producer=Slot.of(NodeId(rotary)),
        ),)
    if is_flash and metadata_producer:
        inputs += (TensorGeometry(PortName("tile_scheduler_metadata"), producer=Slot.of(NodeId(metadata_producer))),)
    output = TensorGeometry(
        PortName("output"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of(out_shape),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of(padded_shape),
                                              format=op_enums.parse_tensor_layout(operands["output_layout"]))),
    )
    sequences = tuple((1, length) for length in geometry["kv_lengths"])
    spec = AttentionKernelSpec(
        variant="flash_mla" if is_flash else "paged_mla", phase="decode",
        batch_size=active, query_tokens=active, num_q_heads=logical, head_dim=latent + rope,
        v_head_dim=latent, sequences=sequences, kv_layout="PA_BBND" if is_flash else "PA_BSND",
        mla=Slot.of(MlaParams(latent, qk_nope_head_dim=latent, qk_rope_head_dim=rope, v_head_dim=latent,
                              head_padding_to=physical)),
        paged=Slot.of(PagedAttentionParams(
            page_size=geometry["page_size"], kv_splits=geometry["kv_splits"],
            page_counts=geometry["page_counts"], s2_base_size=paged_mla.FLASH_KEY_TILE if is_flash else PAGE_TILE,
            source_split_core=geometry["dispatch"] is not None,
        )),
    )
    native_attention = NativeAttentionContract(
        abi, spec, kv_tensor_id=kv_input.producer,
        kv_version=Slot.of(kv_version) if type(kv_version) is int else EMPTY_SLOT,
        sequence_query_spans=tuple(
            FragmentRequestSpans(spans=(IntSpan(lo, hi),)) for lo, hi in geometry["position_ranges"]
        ),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(abi.value), implementation=Slot.of(implementation), caller=Slot.of(declaration["native_entry"]),
        recipe=Slot.of(program_recipe), source=Slot.of(source),
        selection=Slot.of(NativeSelection(implementation=implementation, selection_evidence=branch)),
        batch=Slot.of(active), query_rows=Slot.of(capacity), kv_rows=Slot.of(kv_length),
        block_size=Slot.of(geometry["page_size"]), inputs=inputs, outputs=(output,),
        native_kinds=(native_name.value,),
    )
    b.ops[-1] = replace(
        b.ops[-1], recipe=implementation, source_boundary="kernel",
        capture=Slot.of(replace(b.ops[-1].capture_replay, requires_mutable_task_update=Slot.of(True))),
        ports=OpPortContract(tensor_inputs=inputs, tensor_outputs=(output,)),
        quant=OpQuantContract(query_dtype=Slot.of(DTypeCode.BF16), kv_cache_dtype=Slot.of(DTypeCode.BF16),
                              output_dtype=Slot.of(DTypeCode.BF16)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                attention_contract=Slot.of(native_attention), sequences=tuple(SequenceLengthPair(*seq) for seq in sequences),
                query_rows=Slot.of(active), physical_query_rows=Slot.of(capacity), prepared_heads=Slot.of(physical),
                softmax_scale=Slot.of(float(attention_scale)) if attention_scale is not None else EMPTY_SLOT,
            ),
            lowering=OpLoweringContract(
                native_kind=Slot.of(native_name), aclnn_symbol=Slot.of(abi), native_source=Slot.of(source),
                native_call=Slot.of(call), execution_core=Slot.of("mix"),
            ),
        ),
        padded_shape=padded_shape, launch_shape=padded_shape,
    )
    return name
