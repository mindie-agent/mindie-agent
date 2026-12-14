# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Packed INT8 latent, BF16 RoPE and FP32 scales in a native MLA prolog.

[Role] Describe the per-tile cache ABI and its explicit analytic producer.
[Invariants] D=656 is 512 INT8 + 64 BF16 + 4 FP32 scales, not 656 INT8 values.
  Allocated cache capacity is not per-call traffic. UK and query outputs stay
  BF16. This profile does not reuse the arch22 BF16-cache timing program.
[Timeouts & Locks] Constant geometry arithmetic; no source/capture reads.
[Side-Effect Policy] Builds immutable graph records only.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId
from mindie_agent.sim.ir.leaf_specs import grouped_cache_conversion_work
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import CacheRepresentation
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    FragmentComponentOffset,
    FragmentSemantics,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_head_builders import build_resource_work
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import ABI_V3_NZ, ABI_V4_NZ
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import (
    HOST_ADAPTER_REPOSITORY,
    HOST_ADAPTER_SOURCE,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.invocation import Occurrence
from mindie_agent.sim.schema.operators import (
    FieldDisposition,
    ProgramFragment,
    SemanticRef,
    StateEffect,
    WorkItem,
    WorkSet,
)
from mindie_agent.sim.schema.subgraphs import (
    EventPortSpec,
    PortSet,
    StatePortSpec,
    TensorPortSpec,
)

if TYPE_CHECKING:
    from typing import NotRequired, TypedDict

    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.model_types import LayerPlan

    _PackedSource = dict[str, str | dict[str, str]]

    class _PackedCacheView(TypedDict):
        layout: str
        latent_dtype: str
        rope_dtype: str
        scale_dtype: str
        group_size: int
        payload_bytes: int
        rope_bytes: int
        scale_bytes: int
        row_bytes: int
        component_offsets: dict[str, JsonValue]
        cache_mode: str
        kv_cache_quant_mode: int
        ckvkr_repo_mode: int
        quant_scale_repo_mode: int

    class _PackedPlan(TypedDict):
        cache: _PackedCacheView
        rows: int
        vector: int
        read: int
        write: int
        hbm: int
        groups: int
        query_groups: int
        query_format: str
        query_group_size: int

    class _PackedDeclaration(TypedDict):
        latent_rank: int
        rope_width: int
        token_dtype: NotRequired[str]
        cache_dtype: NotRequired[str]
        packed_cache: NotRequired[_PackedCacheView]
        projection_weight_dtypes: NotRequired[Iterable[str]]
        absorbed_weight_dtype: NotRequired[str]
        norm_dtype: NotRequired[str]
        query_norm_dtype: NotRequired[str]


TARGET_BACKEND: Literal["ascend"] = "ascend"
SOURCE_REF = HOST_ADAPTER_SOURCE
_CACHE_LAYOUT_SOURCE = SourceRef(
    repository=SOURCE_REF.repository,
    revision="8c30e4f491f73cba737a1dacc522894e437cdf3d",
    relative_path="vllm_ascend/attention/utils.py",
    source_sha256="",
)
PACKED_KV_GROUP_SIZE = 128
PACKED_E8M0_GROUP_SIZE = 32
PACKED_KV_LATENT_DIM = 512
PACKED_KV_QUANT_MODE = 3
PACKED_KV_ROPE_DIM = 64
PACKED_KV_SCALE_BYTES = 4

LAYOUT = 'packed_int8_bf16_rope_fp32_scale'
PROFILE = 'mla_prolog_packed_int8_tile128_analytic'
#: Declared query/token projection quant modes.  C8 keeps one INT8 payload
#: row; only the normalized query and projection operands change precision.
INT8_QUERY_FORMAT = 'int8'
MXFP8_QUERY_FORMAT = 'fp8_e4m3'
QUERY_GROUP_SIZES = {INT8_QUERY_FORMAT: 128, MXFP8_QUERY_FORMAT: 32}
SUPPORTED_QUERY_FORMATS = frozenset(QUERY_GROUP_SIZES)
NATIVE_KIND_V3 = ABI_V3_NZ
NATIVE_KIND_V4 = ABI_V4_NZ
TOKEN_PROJECTION_COUNT = 3
BF16_BYTES = int(dtype_bytes('bf16'))
INT64_BYTES = int(dtype_bytes('int64'))
INT32_BYTES = int(dtype_bytes('int32'))
SOURCE: _PackedSource = {
    'caller': {'repository': SOURCE_REF.repository,
               'revision': '8c30e4f491f73cba737a1dacc522894e437cdf3d',
               'path': SOURCE_REF.relative_path, 'lines': '1181-1289'},
    'layout': {'path': _CACHE_LAYOUT_SOURCE.relative_path, 'lines': '69-80'},
    'cache_writer': {'repository': 'ops-transformer',
                     'revision': 'a3925fd49cd256ad478d2faf983bf2961b8ae2c8',
                     'path': 'attention/mla_prolog/op_kernel/arch22/kernel_mla_prolog_split_n_arch22.h',
                     'lines': '1454-1556,1628-1645'},
    'capture_binary_identity': 'not_established; explicit_representation_and_analytic_program',
}
_PACKED_SOURCE = DeclarationSource(
    name="mla_prolog_packed_cache",
    repository=SOURCE_REF.repository,
    revision=_CACHE_LAYOUT_SOURCE.revision,
    path=SOURCE_REF.relative_path,
    line=Slot.of(1181),
)
#: CANN 9.2.1 V4 caller: MXFP8 query/projection with the same C8 cache row.
SOURCE_V4 = {
    'repository': HOST_ADAPTER_REPOSITORY,
    'base_revision': 'nightly-ci-main-a5-openeuler-cann9.2.1-20261111',
    'source_state': 'committed',
    'path': SOURCE_REF.relative_path,
    'symbol': f'PreprocessType.PROLOG_V3/{ABI_V4_NZ}',
    'lines': '1533-1596',
    'cache_layout': {'path': _CACHE_LAYOUT_SOURCE.relative_path, 'lines': '69-80'},
    'capture_binary_identity': 'not_established; declared_cann_921_contract',
}


def view(
    latent: int,
    rope: int,
    group_size: int = PACKED_KV_GROUP_SIZE,
    *,
    query_format: str = INT8_QUERY_FORMAT,
    cache_dtype: str | None = None,
) -> _PackedCacheView:
    if latent != PACKED_KV_LATENT_DIM or rope != PACKED_KV_ROPE_DIM or group_size != PACKED_KV_GROUP_SIZE:
        raise ModelingError('mla_prolog_packed_int8_requires_latent512_rope64_tile128')
    if query_format not in SUPPORTED_QUERY_FORMATS:
        raise ModelingError('mla_prolog_packed_query_format_unsupported')
    allowed_cache = (
        {INT8_QUERY_FORMAT, MXFP8_QUERY_FORMAT}
        if query_format == MXFP8_QUERY_FORMAT
        else {INT8_QUERY_FORMAT}
    )
    if cache_dtype is None:
        latent_dtype = INT8_QUERY_FORMAT
    else:
        latent_dtype = str(cache_dtype).strip().lower()
        if latent_dtype not in allowed_cache:
            raise ModelingError('mla_prolog_v3_cache_layout_dtype_mismatch')
    return {'layout': LAYOUT, 'latent_dtype': latent_dtype, 'rope_dtype': 'bf16',
            'scale_dtype': 'fp32', 'group_size': group_size,
            'payload_bytes': latent, 'rope_bytes': rope * 2,
            'scale_bytes': latent // group_size * PACKED_KV_SCALE_BYTES,
            'row_bytes': latent + rope * 2 + latent // group_size * PACKED_KV_SCALE_BYTES,
            'component_offsets': {'latent': 0, 'rope': latent, 'scales': latent + rope * 2},
            'cache_mode': 'PA_BSND', 'kv_cache_quant_mode': PACKED_KV_QUANT_MODE,
            'ckvkr_repo_mode': 1, 'quant_scale_repo_mode': 1}


def packed_operand_scales(
    *, tokens: int, hidden: int, local_heads: int, q_lora_rank: int,
    kv_lora_rank: int, qk_nope_head_dim: int, qk_rope_head_dim: int,
    query_format: str,
) -> tuple[str, tuple[int, int], str, tuple[tuple[int, int], ...]]:
    """Return CANN-exact (token_scale_dtype, shape, proj_scale_dtype, shapes) by query format."""
    if query_format not in SUPPORTED_QUERY_FORMATS:
        raise ModelingError('mla_prolog_packed_query_format_unsupported')
    uq_qr_cols = local_heads * (qk_nope_head_dim + qk_rope_head_dim)
    dkv_kr_cols = kv_lora_rank + qk_rope_head_dim
    if query_format == MXFP8_QUERY_FORMAT:
        hidden_groups = hidden // PACKED_E8M0_GROUP_SIZE
        q_lora_groups = q_lora_rank // PACKED_E8M0_GROUP_SIZE
        return (
            'fp8_e8m0',
            (tokens, hidden_groups),
            'fp8_e8m0',
            ((q_lora_rank, hidden_groups), (uq_qr_cols, q_lora_groups), (dkv_kr_cols, hidden_groups)),
        )
    return (
        'fp32',
        (tokens, 1),
        'fp32',
        ((1, q_lora_rank), (1, uq_qr_cols), (1, dkv_kr_cols)),
    )


def _packed_plan(
    *, plan: LayerPlan, rows: int, query_format: str = INT8_QUERY_FORMAT,
    cache_dtype: str | None = None,
) -> _PackedPlan:
    cache = view(
        plan.kv_lora_rank, plan.qk_rope_head_dim,
        query_format=query_format, cache_dtype=cache_dtype,
    )
    if type(rows) is not int or isinstance(rows, bool) or rows < 0:
        raise ModelingError('mla_prolog_packed_requires_nonnegative_rows')
    if query_format not in SUPPORTED_QUERY_FORMATS:
        raise ModelingError('mla_prolog_packed_query_format_unsupported')
    width = plan.kv_lora_rank
    query_groups = -(-width // QUERY_GROUP_SIZES[query_format])
    groups = width // cache['group_size']
    vector = grouped_cache_conversion_work(rows, width, cache["group_size"])
    read = (rows * ((width + plan.qk_rope_head_dim) * BF16_BYTES + INT64_BYTES)
            + INT32_BYTES)
    return {
        'cache': cache, 'rows': rows, 'vector': vector,
        'read': read, 'write': rows * cache['row_bytes'],
        'hbm': read + rows * cache['row_bytes'],
        'groups': groups, 'query_groups': query_groups,
        'query_format': query_format,
        'query_group_size': QUERY_GROUP_SIZES[query_format],
    }


def packed_contract(
    *, plan: LayerPlan, rows: int, occurrence: Occurrence | None = None,
    query_format: str = INT8_QUERY_FORMAT, cache_dtype: str | None = None,
) -> ProgramFragment:
    """Typed packed-cache writer contract with component offsets and scales."""
    if occurrence is not None and not isinstance(occurrence, Occurrence):
        raise ModelingError('mla_prolog_packed_occurrence_invalid')
    spec = _packed_plan(plan=plan, rows=rows, query_format=query_format, cache_dtype=cache_dtype)
    cache = spec['cache']
    return ProgramFragment(
        'mla_prolog_packed_cache',
        occurrence=Slot.of(occurrence) if occurrence is not None else Slot(),
        semantic_refs=(SemanticRef('subgraph', 'mla_attention', role='mla_prolog_cache_store'),),
        semantics=FragmentSemantics(
            implementation=Slot.of('mla_prolog_packed_int8_tile128_analytic'),
            layout=Slot.of(op_enums.parse_tensor_layout(cache['layout'])),
            latent_dtype=Slot.of(DTypeCode(cache['latent_dtype'])),
            rope_dtype=Slot.of(DTypeCode(cache['rope_dtype'])),
            scale_dtype=Slot.of(DTypeCode(cache['scale_dtype'])),
            group_size=Slot.of(cache['group_size']),
            payload_bytes=Slot.of(cache['payload_bytes']),
            rope_bytes=Slot.of(cache['rope_bytes']),
            scale_bytes=Slot.of(cache['scale_bytes']),
            row_bytes=Slot.of(cache['row_bytes']),
            component_offsets=(
                FragmentComponentOffset(PortName('latent'), 0),
                FragmentComponentOffset(PortName('rope'), cache['payload_bytes']),
                FragmentComponentOffset(PortName('scales'), cache['payload_bytes'] + cache['rope_bytes']),
            ),
            cache_mode=Slot.of(op_enums.parse_tensor_layout(cache['cache_mode'])),
            kv_cache_quant_mode=Slot.of(cache['kv_cache_quant_mode']),
            ckvkr_repo_mode=Slot.of(op_enums.parse_repo_mode(str(cache['ckvkr_repo_mode']))),
            quant_scale_repo_mode=Slot.of(op_enums.parse_repo_mode(str(cache['quant_scale_repo_mode']))),
            query_format=Slot.of(op_enums.parse_numeric_format(spec['query_format'])),
            query_group_size=Slot.of(spec['query_group_size']),
            rows=Slot.of(spec['rows']),
            source=Slot.of(_PACKED_SOURCE),
            unresolved_fields=('capture_binary_identity', 'native_instruction_tiling'),
        ),
        ports=PortSet(
            tensor_in=(
                TensorPortSpec('kv_latent_norm', 'in', 'activation',
                               dtype='bf16', layout_kind='ND', scope='layer'),
                TensorPortSpec('rope_input', 'in', 'activation',
                               dtype='bf16', layout_kind='ND', scope='layer'),
            ),
            tensor_out=(
                TensorPortSpec('packed_cache', 'out', 'packed_latent_cache',
                               dtype=('mixed_fp8_bf16' if cache['latent_dtype'] == MXFP8_QUERY_FORMAT else 'mixed_int8_bf16'),
                               layout_kind=cache['cache_mode'], scope='cohort'),
                TensorPortSpec('packed_scale', 'out', 'quant_scale',
                               dtype=cache['scale_dtype'], layout_kind='ND',
                               scope='cohort'),
            ),
            state_out=(
                StatePortSpec('kv_cache_state', 'out', 'paged_latent_kv',
                              scope='cohort', readiness='producer_complete'),
            ),
            event_in=(EventPortSpec('kv_latent_ready', 'in', 'ready'),),
            event_out=(EventPortSpec('done', 'out', 'complete'),),
        ),
        work=WorkSet((
            WorkItem('hbm', spec['hbm'], 'bytes', 'issued', 'selected_packed_writer'),
            WorkItem('mte2', spec['read'], 'bytes', 'issued', 'selected_packed_writer'),
            WorkItem('mte3', spec['write'], 'bytes', 'issued', 'selected_packed_writer'),
            WorkItem('vector', spec['vector'], 'operations', 'issued',
                     'analytic_quantization_and_scatter'),
        )),
        state_effects=(
            StateEffect('kv_cache', 'write', condition='active_rows',
                        arbiter='packed_cache_writer'),
        ),
        field_effects=(
            FieldDisposition('kv_latent.dtype', 'rewrite',
                             source=f"bf16 normalized latent -> {cache['latent_dtype']} payload"),
            FieldDisposition('rope.dtype', 'preserve'),
            FieldDisposition('scale.dtype', 'rewrite',
                             source='fp32 group scale written in packed row'),
            FieldDisposition('layout', 'rewrite', source='PA_BSND packed row'),
            FieldDisposition('cache.alias', 'preserve',
                             source='cache_output_alias'),
        ),
        notes=('D=656 is 1-byte latent payload + bf16 rope + fp32 scales, not one dtype',
               'work is the actual packed writer traffic and quantization ops'),
    )


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    return phase


def store_logical(
    *,
    prefix: str,
    name: str,
    deps: Sequence[str],
    rows: int,
    plan: LayerPlan,
    stage: int = 0,
    layer: int = 0,
    requests: tuple[str, ...] = (),
    phase: SsaBridgePhase = "decode",
    query_format: str = INT8_QUERY_FORMAT,
    cache_dtype: str | None = None,
) -> LogicalOpNode:
    """Emit the packed MLA KV-cache store strictly as a pure SSA ``LogicalOpNode``."""
    cache = view(
        plan.kv_lora_rank, plan.qk_rope_head_dim,
        query_format=query_format, cache_dtype=cache_dtype,
    )
    if type(rows) is not int or isinstance(rows, bool) or rows < 0:
        raise ModelingError('mla_prolog_packed_requires_nonnegative_rows')
    latent_dt = DTypeCode(cache['latent_dtype'])
    packed_cache = CacheRepresentation(
        region=name,
        dtype=latent_dt,
        scale_dtype=Slot.of(DTypeCode(cache['scale_dtype'])),
        suffix_dtype=Slot.of(DTypeCode(cache['rope_dtype'])),
        group_size=Slot.of(cache['group_size']),
        suffix_elements=Slot.of(plan.qk_rope_head_dim),
        row_bytes=Slot.of(cache['row_bytes']),
        layout=Slot.of(op_enums.parse_tensor_layout(cache['layout'])),
    )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase),
        stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (rows, cache['row_bytes']), latent_dt)
    ssa.cache_store(
        x_val,
        kind="cache_store",
        cache_format=Slot.of(packed_cache),
        cache_kind=Slot.of("mla"),
        row_bytes=Slot.of(cache['row_bytes']),
        output_dtype=Slot.of(latent_dt),
        name=name,
    )
    (node,) = ssa.emit_logical_nodes(stage=stage, requests=requests, phase=phase)
    spec = _packed_plan(
        plan=plan, rows=rows, query_format=query_format, cache_dtype=cache_dtype,
    )
    rw = build_resource_work(
        aiv_ops=float(spec['vector']),
        mte2_aiv_bytes=float(spec['read']),
        write_bytes=float(spec['write']),
        hbm_read_bytes=max(0.0, float(spec['hbm']) - float(spec['write'])),
        hbm_write_bytes=float(spec['write']),
    )
    return replace(
        node,
        data_deps=tuple(deps),
        quant=replace(node.quant, input_dtype=Slot.of(DTypeCode.BF16)),
        execution=replace(
            node.execution,
            attention=replace(
                node.execution.attention,
                cache_kind=Slot.of("mla"),
                cache_visible=Slot.of(True),
                packed_cache=Slot.of(packed_cache),
                cache_producer=Slot.of(NodeId('analytic_tile128_quantization_and_packed_scatter')),
            ),
            moe=replace(node.execution.moe, shared_owner=Slot.of(False)),
            lowering=replace(
                node.execution.lowering,
                source=Slot.of(_PACKED_SOURCE),
                resource_work=Slot.of(rw),
            ),
        ),
    )


_store_logical = store_logical


def validate_view(declaration: _PackedDeclaration) -> None:
    """One C8 row ABI; INT8 and MXFP8 query/projection modes share it."""
    token = declaration.get('token_dtype')
    if token not in SUPPORTED_QUERY_FORMATS:
        raise ModelingError(
            'mla_prolog_packed_requires_declared_token_projections_bf16_uk_and_tile128_cache')
    allowed_cache = {'int8', 'fp8_e4m3'} if token == MXFP8_QUERY_FORMAT else {'int8'}
    cache_dtype = declaration.get('cache_dtype')
    if cache_dtype not in allowed_cache:
        raise ModelingError(
            'mla_prolog_packed_requires_declared_token_projections_bf16_uk_and_tile128_cache')
    expected = view(
        declaration['latent_rank'], declaration['rope_width'],
        query_format=token, cache_dtype=cache_dtype,
    )
    if (declaration.get('packed_cache') != expected
            or tuple(declaration.get('projection_weight_dtypes', ())
                     ) != (token,) * TOKEN_PROJECTION_COUNT
            or declaration.get('absorbed_weight_dtype') != 'bf16'
            or declaration.get('norm_dtype') != 'bf16'
            or declaration.get('query_norm_dtype') != token):
        raise ModelingError(
            'mla_prolog_packed_requires_declared_token_projections_bf16_uk_and_tile128_cache')
