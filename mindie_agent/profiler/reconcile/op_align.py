# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Align kernel occurrences and compare frozen physical work.

[Role] Compare expected work against recorded ABI, geometry, and capture evidence.
[Invariants] Match injectively under capture-backed partial orders and certify across all inclusion-maximal histories.
[Timeouts & Locks] Index candidates and solve independent components in memory without locks.
[Side-Effect Policy] Alignment and comparison perform no I/O.
"""

from bisect import bisect_left
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from itertools import groupby
from math import isfinite, prod
from operator import itemgetter
from pathlib import PurePath
from re import compile as re_compile
from shlex import join as shell_join
from typing import Literal, NamedTuple, TypedDict

from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, lookup_abi_signature
from mindie_agent.contracts.cann_op_taxonomy import (
    classify_cann_op,
    extract_cann_compound_api_stem,
    strip_cann_host_api_prefix,
)
from mindie_agent.contracts.ir.hardware import MAX_HBM_RW_ALPHA, hbm_service_time
from mindie_agent.contracts.reconciliation import (
    OBSERVED_KERNEL_FAMILIES,
    AlignmentCertification,
    ExpectedAttentionGeometry,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedMatrixGeometry,
    ExpectedTensorLayout,
    Layer1OpDiff,
    ObservedKernelRecord,
    OccurrenceKey,
    ReconciliationBoundType,
    ReconciliationCollectiveKind,
    ReconciliationCoreType,
    error_percent,
)

from .classify import (
    FUSED_QKV_ROTARY_KERNELS,
    classify_observed_kernel_signature,
    classify_observed_pmu_bottleneck,
    mhc_stage,
    pp_direction,
)

_MC2_KINDS = frozenset({"mc2_dispatch", "mc2_combine"})
_CANN_API_VERSION = re_compile(r"v[0-9]+$")
_FUSED_QKV_ROTARY_FAMILY = "split_qkv_rmsnorm_rope"
_QUANT_BATCH_MATMUL_V3 = "quantbatchmatmulv3"
_GROUPED_SWIGLU = "groupedmatmulswigluquant"
_GROUPED_SWIGLU_V2 = "groupedmatmulswigluquantv2"
_GROUPED_SWIGLU_WEIGHTS = {_GROUPED_SWIGLU: 1, _GROUPED_SWIGLU_V2: 3}
_SPARSE_ATTENTION = (
    "sparseflashattention", "sparseflashattentionvllm", "fusedscattercopysparseflashattention",
    "kvquantsparseflashattention", "flashmla",
)
_LIGHTNING_INDEXERS = (
    "lightningindexer", "lightningindexerv2", "quantlightningindexer", "quantlightningindexerv2",
    "innerlightningindexerv2", "fusedlightningindexermanage",
)
_QUANT_EPILOGUES = {
    "torch_npu.npu_dynamic_quant": "ascendquantv2",
    "addrmsnormdynamicquantv2": "addrmsnormquant",
    "swigluquant": "dequantswigluquant",
}
_DYNAMIC_QUANT_APIS = frozenset({"torch_npu.npu_dynamic_quant", "dynamicmxquant"})
_PA_CACHE_SCATTER = "_c_ascend.npu_scatter_pa_kv_cache"
_FUSED_LATENT_CACHE_STORE = "kvrmsnormropecache"
# ScatterPaCache takes the payload first. ScatterNdUpdateSk takes data, indices, updates.
_CACHE_UPDATE_PORTS = {"scatterpacache": 0, "scatterndupdatesk": 2}
_ROTARY_MUL = "torch_npu.npu_rotary_mul"
_INTERLEAVE_ROPE = "interleaverope"
_CAPTURE_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "quantmatmulv4": (_QUANT_BATCH_MATMUL_V3,),
    "quantmatmulv5": (_QUANT_BATCH_MATMUL_V3,),
    "quantmatmulweightnz": (_QUANT_BATCH_MATMUL_V3,),
    "groupedmatmulswigluquantweightnz": (_GROUPED_SWIGLU,),
    "groupedmatmulswigluquantweightnzv2": (_GROUPED_SWIGLU_V2,),
    "groupedmatmulv4": tuple(_GROUPED_SWIGLU_WEIGHTS),
    **{symbol: _SPARSE_ATTENTION for symbol in (*_SPARSE_ATTENTION, "fusedinferattentionscore")},
    **dict.fromkeys(_LIGHTNING_INDEXERS, _LIGHTNING_INDEXERS),
    **{api: (native,) for api, native in _QUANT_EPILOGUES.items()},
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda": ("chunkkdafwdprepare", "chunkkdafwdfinalize"),
    "layernorm": ("layernormv3", "layernormv4"),
    _PA_CACHE_SCATTER: ("scatterpakvcache", *_CACHE_UPDATE_PORTS, _FUSED_LATENT_CACHE_STORE),
    _ROTARY_MUL: (_INTERLEAVE_ROPE,),
}
_CAPTURE_DEVICE_TYPES = frozenset(
    symbol for expansion in _CAPTURE_EXPANSIONS.values() for symbol in expansion
)

_MatchPhase = Literal["exact", "normalized", "expansion", "family"]
_PHASES: tuple[_MatchPhase, ...] = ("exact", "normalized", "expansion", "family")


def _symbol(symbol: str) -> str:
    return symbol.strip().casefold()


def _normalized(symbol: str) -> str:
    symbol = _symbol(symbol)
    if direction := pp_direction(symbol):
        return direction
    for prefix in ("hcom", "hccl"):
        if symbol.startswith(prefix):
            return symbol.removeprefix(prefix).replace("_", "")
    operator = strip_cann_host_api_prefix(symbol)
    # API and bare op spellings carry their own identity, even when the
    # registry also uses the bare spelling as an alias for another ABI.
    if operator != symbol or symbol.isalnum():
        return operator
    signature = resolve_captured_signature(DEFAULT_ABI_REGISTRY, op_type=symbol, name=symbol)
    return strip_cann_host_api_prefix(_symbol(signature.abi_id)) if signature is not None else symbol


def _observed_symbols(row: ObservedKernelRecord) -> tuple[str, ...]:
    symbols = []
    for label in (row.name, row.kernel_type):
        symbol = _symbol(label)
        if symbol and symbol != "n/a":
            symbols.append(symbol)
            if stem := extract_cann_compound_api_stem(symbol):
                symbols.append(stem)
            else:
                stem, separator, _ = symbol.partition("_")
                if separator and (signature := lookup_abi_signature(name=stem)) and _symbol(signature.abi_id) == stem:
                    symbols.append(stem)
    return tuple(dict.fromkeys(symbols, False))


def _observed_tokens(row: ObservedKernelRecord, phase: _MatchPhase) -> tuple[str, ...]:
    if phase == "family":
        if direction := pp_direction(row.kernel_type, row.name):
            return (direction,)
        classified, _ = classify_observed_kernel_signature(row.name, row.kernel_type)
        if classified == "rotary" and FUSED_QKV_ROTARY_KERNELS.intersection(_observed_symbols(row)):
            return (_FUSED_QKV_ROTARY_FAMILY,)
        family = mhc_stage(row.kernel_type, row.name) if classified == "mhc" else row.family
        return (family,) if family and family != "unknown" else ()
    symbols = _observed_symbols(row)
    if phase == "expansion":
        # msprof can encode the device type in the name alone.
        name = _symbol(row.name)
        native = name.rsplit("_", 1)[-1]
        if extract_cann_compound_api_stem(name) and native in _CAPTURE_DEVICE_TYPES:
            symbols = (*symbols, native)
    return symbols if phase == "exact" else tuple(dict.fromkeys(map(_normalized, symbols), False))


def _predicted_tokens(kernel: ExpectedKernelSpec, phase: _MatchPhase) -> tuple[str, ...]:
    if phase == "exact":
        return (_symbol(kernel.aclnn_symbol),)
    operator = _normalized(kernel.aclnn_symbol)
    if phase == "normalized":
        return (operator,)
    if phase == "expansion":
        expansion = tuple(map(_normalized, kernel.device_kernel_expansion))
        return tuple(dict.fromkeys((*expansion, *_CAPTURE_EXPANSIONS.get(operator, ())), False))
    if direction := pp_direction(kernel.aclnn_symbol):
        return (direction,)
    if _symbol(kernel.aclnn_symbol) in FUSED_QKV_ROTARY_KERNELS:
        return (_FUSED_QKV_ROTARY_FAMILY,)
    family, _ = classify_observed_kernel_signature(kernel.aclnn_symbol, "")
    if family == "mhc" and (stage := mhc_stage(kernel.aclnn_symbol)):
        return (stage,)
    if family == "unknown":
        return (kernel.family,) if kernel.family in OBSERVED_KERNEL_FAMILIES and kernel.family != "unknown" else ()
    return (family,)


_NZ_PHYSICAL_RANK = 4
_NZ_TILE_ROWS = 16
_NZ_LOGICAL_ALIGNMENTS = (_NZ_TILE_ROWS, 32)
_INT4_DTYPES = frozenset({"int4", "uint4", "w4a8", "w4a16"})
_FP4_DTYPES = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1"})
_NIBBLES_PER_BYTE = 2
_NIBBLES_PER_WORD = 8
_ATTENTION_DATA_OPERANDS = 3  # Query, key, and value precede optional inputs.
_KV_3D_RANK = 3  # Paged flat channels or token-major heads.
_PAGED_KV_HEAD_RANK = 4  # Blocks, block size, heads, head dimension.
_PAGED_KV_NZ_RANK = 5  # Blocks, heads, head tiles, block size, channels per tile.
_PAGED_KV_FP16_C0 = 16  # Also used by BF16.
_PAGED_KV_INT8_C0 = 32
_FUSED_QKV_ROTARY_SHARED_PORTS = 2  # Packed QKV and Q RMS weight.
_SWIGLU_INPUT_BRANCHES = 2
_HEAD_FAMILIES = frozenset({"logits", "lm_head"})
_BODY_ANCHORS = frozenset({"attention", "mla", "paged_mla", "mqsmla", "grouped_gemm", "linear_attention", "gdn", "kda"})
_MOE_FAMILIES = frozenset({"grouped_gemm", "grouped_moe", "moe_routing", "moe_transport", "router", "megamoe"})
_CANN_MOE_FAMILIES = frozenset({"MoE_GMM", "MoE_Routing", "MoE_MC2"})
_DIRECTED_PP_COLLECTIVES: dict[str, ReconciliationCollectiveKind] = {
    "send": "pp_p2p", "recv": "pp_p2p", "receive": "pp_p2p",
}
_L_STAR_FLOOR_FRACTION = 0.95
_BYTES_PER_US_PER_GBPS = 1_000


def predicted_collective(kernel: ExpectedKernelSpec) -> ReconciliationCollectiveKind | None:
    collective = kernel.collective
    if kernel.spec_kind == "collective" and collective is not None:
        # The PP plan records the transport algorithm as direct_peer, while
        # the selected HCCL entrypoint declares the directional wire op.
        if collective.comm_axis == "pp" and pp_direction(kernel.aclnn_symbol):
            return "pp_p2p"
        return (_DIRECTED_PP_COLLECTIVES.get(collective.collective.casefold())
                or classify_observed_kernel_signature(collective.collective, "")[1])
    return classify_observed_kernel_signature(kernel.aclnn_symbol, kernel.family)[1]


def _is_nz(layout: str) -> bool:
    return layout.upper() == "NZ" or layout.upper().startswith("FRACTAL_NZ")


def _nz_shape(shape: tuple[int, ...], layout: str) -> tuple[int, ...]:
    if _is_nz(layout) and len(shape) >= _NZ_PHYSICAL_RANK and shape[-2] == _NZ_TILE_ROWS:
        n_tiles, m_tiles, m0, n0 = shape[-_NZ_PHYSICAL_RANK:]
        return (*shape[:-_NZ_PHYSICAL_RANK], m_tiles * m0, n_tiles * n0)
    return shape


def _shape_matches(shape: tuple[int, ...], layout: str, expected: ExpectedTensorLayout) -> bool:
    return (shape in (expected.logical_shape, expected.physical_shape)
            or _nz_shape(shape, layout) == _nz_shape(expected.physical_shape, expected.storage_format))


def _compatible_core(pred: ReconciliationCoreType, obs: ReconciliationCoreType | None, *, collective: bool = False) -> bool:
    return (obs is None or obs == pred
            or (collective and (pred, obs) in (("AIV", "HCCL"), ("HCCL", "AIV"), ("AICPU", "HCCL"), ("HCCL", "AICPU")))
            or (obs in {"AIC", "AIV", "MIX"} and pred in {"AIC", "AIV", "MIX"} and "MIX" in (pred, obs)))


def _tensor_shape(shape: tuple[int, ...], formats: tuple[str, ...], index: int) -> tuple[int, ...]:
    return _nz_shape(shape, formats[index] if index < len(formats) else "")


def _output_shape(row: ObservedKernelRecord) -> tuple[int, ...]:
    output = row.output_shapes.strip(' "').partition(";")[0]
    axes = tuple(value.strip() for value in output.split(","))
    return _tensor_shape(tuple(map(int, axes)), row.output_formats, 0) if all(
        value.isdecimal() for value in axes
    ) else ()


def _head_geometry(spec: ExpectedMatrixGeometry, row: ObservedKernelRecord) -> bool:
    """Require vocab width from an output or weight, and check the other dimensions when recorded."""
    inputs = row.input_shapes or ()
    token_rows = {spec.m, spec.padded_m} - {0}
    if inputs and inputs[0]:
        activation = _tensor_shape(inputs[0], row.input_formats, 0)
        if activation[-1] != spec.k or prod(activation[:-1]) not in token_rows:
            return False
    has_weight = len(inputs) > 1 and bool(inputs[1])
    if has_weight:
        weight = _tensor_shape(inputs[1], row.input_formats, 1)
        if weight not in ((spec.n, spec.k), (spec.k, spec.n)):
            return False
    output_text = row.output_shapes.strip().strip('"').partition(";")[0].strip()
    if output_text.upper() in {"", "N/A", "NULL"}:
        return has_weight
    output = _output_shape(row)
    return bool(output) and output[-1] == spec.n and prod(output[:-1]) in token_rows


def _grouped_geometry(spec: ExpectedMatrixGeometry, row: ObservedKernelRecord) -> bool:
    """Match the expert projection's feature axes. Dispatch determines the row count."""
    if (spec.variant != "grouped_gemm" or not spec.k or not spec.n or not row.input_shapes
            or len(row.input_shapes) < 2):
        return True
    activation = _tensor_shape(row.input_shapes[0], row.input_formats, 0)
    weight = _tensor_shape(row.input_shapes[1], row.input_formats, 1)
    weight_dtype = spec.dtype_b.casefold()
    if (len(activation) != 2 or len(weight) != 3
            or not (weight_dtype in {"bf16", "fp16", "fp32", "int8"} or weight_dtype.startswith("fp8"))):
        return True
    return activation[-1] == spec.k and (weight[1], weight[2]) in ((spec.k, spec.n), (spec.n, spec.k))


def _matrix_pack(dtype: str, row: ObservedKernelRecord, index: int) -> int:
    expected = dtype.casefold()
    if expected not in _INT4_DTYPES | _FP4_DTYPES or index >= len(row.input_dtypes):
        return 1
    observed = row.input_dtypes[index].casefold().removeprefix("dt_")
    if observed in {"int8", "uint8", "float4_e2m1fn_x2"}:
        return _NIBBLES_PER_BYTE
    if ((observed == "int32" and expected in _INT4_DTYPES)
            or (observed in {"float", "float32", "fp32"} and expected in _FP4_DTYPES)):
        return _NIBBLES_PER_WORD
    return 1


def _matrix_nz_axes(
    raw: tuple[int, ...], shape: tuple[int, ...], layout: str,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(raw) != len(shape):
        return (raw[-2],), (raw[-1],)
    if _is_nz(layout):
        return _NZ_LOGICAL_ALIGNMENTS, _NZ_LOGICAL_ALIGNMENTS
    return (), ()


def _matrix_axis_matches(observed: int, expected: int, tiles: tuple[int, ...], pack: int = 1) -> bool:
    extent = observed * pack
    return extent == expected or any(
        extent == (expected + alignment - 1) // alignment * alignment
        for alignment in (tile * pack for tile in tiles)
    )


def _weight_axes_match(
    row: ObservedKernelRecord, index: int, spec: ExpectedMatrixGeometry, *, output_width: int = 0,
) -> bool:
    assert row.input_shapes is not None
    raw = row.input_shapes[index]
    weight = _tensor_shape(raw, row.input_formats, index)
    layout = row.input_formats[index] if index < len(row.input_formats) else ""
    w0, w1 = weight[-2:]
    w0_tiles, w1_tiles = _matrix_nz_axes(raw, weight, layout)
    b_pack = _matrix_pack(spec.dtype_b, row, index)
    # A transposed view can move the packed axis. In physical NZ it is the inner N0 lane.
    packs = [(1, b_pack)]
    if len(raw) == len(weight) and b_pack > 1:
        packs.append((b_pack, 1))
    # Some W4A8 deployments retain full-width INT8 weights for individual
    # projections. The output confirms the logical N independently of storage.
    if b_pack > 1 and output_width == spec.n and (w0, w1) in ((spec.k, spec.n), (spec.n, spec.k)):
        return True
    return any(
        _matrix_axis_matches(w0, d0, w0_tiles, pack0) and _matrix_axis_matches(w1, d1, w1_tiles, pack1)
        for d0, d1 in ((spec.k, spec.n), (spec.n, spec.k))
        for pack0, pack1 in packs
    )


def _fused_grouped_geometry(spec: ExpectedMatrixGeometry, row: ObservedKernelRecord, index: int) -> bool:
    shapes = row.input_shapes or ()
    output = _output_shape(row)
    if (len(shapes) <= index or len(shapes[0]) != 2 or shapes[0][-1] != spec.k
            or len(_tensor_shape(shapes[index], row.input_formats, index)) != 3):
        return False
    if output and (len(output) != 2 or output[0] != shapes[0][0] or output[-1] * _SWIGLU_INPUT_BRANCHES != spec.n):
        return False
    return _weight_axes_match(row, index, spec, output_width=output[-1] * _SWIGLU_INPUT_BRANCHES if output else 0)


def _dense_matrix_geometry(
    spec: ExpectedMatrixGeometry, inputs: tuple[ExpectedTensorLayout, ...], row: ObservedKernelRecord,
) -> bool:
    """Check the activation and weight geometry recorded by a dense matrix call."""
    if spec.is_grouped or min(spec.m, spec.k, spec.n) <= 0:
        return True
    shapes = row.input_shapes or ()
    operands = []
    for index, raw in enumerate(shapes):
        # An absent leading descriptor still occupies its ABI slot. Later
        # two-dimensional scale or bias inputs cannot supply that geometry.
        if not raw or any(dim <= 0 for dim in raw):
            break
        shape = _tensor_shape(raw, row.input_formats, index)
        if len(shape) >= 2:
            layout = row.input_formats[index] if index < len(row.input_formats) else ""
            operands.append((index, raw, shape, layout))
            if len(operands) == 2:
                break
    if len(operands) < 2:
        return True
    (a_index, a_raw, activation, a_layout), (b_index, b_raw, _, b_layout) = operands
    v3 = _QUANT_BATCH_MATMUL_V3 in _observed_tokens(row, "expansion")
    output = _output_shape(row) if v3 else ()
    if output and output[-1] != spec.n:
        return False
    if (len(inputs) >= 2 and _shape_matches(a_raw, a_layout, inputs[0])
            and _shape_matches(b_raw, b_layout, inputs[1])):
        return True

    a_pack = _matrix_pack(spec.dtype_a, row, a_index)
    a_rows, a_width = activation[-2:]
    row_tiles, width_tiles = _matrix_nz_axes(a_raw, activation, a_layout)
    width_pack = a_pack
    if spec.transpose_a:
        a_rows, a_width = a_width, a_rows
        width_tiles = row_tiles
    if a_rows <= 0 or not _matrix_axis_matches(a_width, spec.k, width_tiles, width_pack):
        return False

    return _weight_axes_match(row, b_index, spec, output_width=output[-1] if output else 0)


def _paged_kv_geometry(
    shape: tuple[int, ...], spec: ExpectedAttentionGeometry, head_dims: set[int],
) -> bool:
    """Compare cache channels independently of the allocator's block count."""
    if any(dim <= 0 for dim in shape):
        return False
    if len(shape) == _PAGED_KV_NZ_RANK:
        _, heads, head_tiles, _, c0 = shape
        return (heads == spec.num_kv_heads and c0 in {_PAGED_KV_FP16_C0, _PAGED_KV_INT8_C0}
                and head_tiles * c0 in head_dims)
    if len(shape) == _PAGED_KV_HEAD_RANK:
        # MLA's BNSD cache export places its single latent head before block size.
        return shape[-1] in head_dims and (
            shape[-2] == spec.num_kv_heads
            or (spec.kv_lora_rank is not None and shape[-3] == spec.num_kv_heads)
        )
    if len(shape) == _KV_3D_RANK:
        return any(shape[-1] == spec.num_kv_heads * dim for dim in head_dims) or (
            shape[-2] == spec.num_kv_heads and shape[-1] in head_dims
        )
    return False


def _explicit_kv_matches(
    raw: tuple[int, ...], fmt: str, layout: ExpectedTensorLayout, spec: ExpectedAttentionGeometry,
) -> bool:
    if not spec.paged_kv:
        # Contiguous K/V rows are part of the invocation geometry. Only
        # paged pools can vary their capacity independently of that work.
        return _shape_matches(raw, fmt, layout)
    if raw in (layout.logical_shape, layout.physical_shape):
        return True
    if len(raw) == _PAGED_KV_NZ_RANK:
        # PA_NZ has its own tile order even when msprof labels it FRACTAL_NZ.
        return _paged_kv_geometry(raw, spec, _kv_head_dims(spec, layout))
    return _shape_matches(raw, fmt, layout) or _paged_kv_geometry(_nz_shape(raw, fmt), spec, _kv_head_dims(spec, layout))


def _kv_head_dims(spec: ExpectedAttentionGeometry, layout: ExpectedTensorLayout | None = None) -> set[int]:
    dims = {spec.head_dim}
    if layout is not None and (width := layout.logical_shape[-1]) != spec.num_kv_heads * spec.head_dim:
        dims.add(width)
    if spec.kv_lora_rank is not None:
        dims.add(spec.kv_lora_rank)
    return dims


def _query_heads_match(shape: tuple[int, ...], spec: ExpectedAttentionGeometry, head_dim: int) -> bool:
    return bool(shape) and min(shape) > 0 and (
        shape[-1] == spec.num_q_heads * spec.head_dim
        or (len(shape) >= 2 and shape[-1] == head_dim and shape[-2] == spec.num_q_heads)
    )


def _query_layout_matches(
    raw: tuple[int, ...], fmt: str, layout: ExpectedTensorLayout, spec: ExpectedAttentionGeometry,
) -> bool:
    if min(raw) <= 0:
        return False
    if _shape_matches(raw, fmt, layout):
        return True
    shape = _nz_shape(raw, fmt)
    head_dim = layout.logical_shape[-1] if spec.kv_lora_rank is not None and layout.logical_shape else spec.head_dim
    if not _query_heads_match(shape, spec, head_dim):
        return False
    # An unpadded reshape must flatten or expand axes. A padded export also
    # has an independently declared physical element count at the same rank.
    size, logical_size = prod(shape), prod(layout.logical_shape)
    if size == logical_size and len(shape) != len(layout.logical_shape):
        return True
    physical = _nz_shape(layout.physical_shape, layout.storage_format)
    return bool(physical) and min(physical) > 0 and size == prod(physical) and (
        size > logical_size or len(shape) != len(physical)
    )


def _attention_layouts_match(
    spec: ExpectedAttentionGeometry, inputs: tuple[ExpectedTensorLayout, ...], row: ObservedKernelRecord,
) -> bool:
    """Validate explicit Q/K/V layouts, including reshaped queries and paged pools."""
    shapes = row.input_shapes or ()
    count = min(len(shapes), _ATTENTION_DATA_OPERANDS)
    for i, (raw, layout) in enumerate(zip(shapes[:count], inputs[:count], strict=True)):
        fmt = row.input_formats[i] if i < len(row.input_formats) else ""
        if not raw:
            continue
        if i == 0:
            if not _query_layout_matches(raw, fmt, layout, spec):
                return False
        elif not _explicit_kv_matches(raw, fmt, layout, spec):
            return False
    return True


def _unabsorbed_mla_geometry(
    spec: ExpectedAttentionGeometry, shapes: tuple[tuple[int, ...], ...],
) -> bool | None:
    """Check expanded MLA heads when the plan describes a single latent KV head."""
    nope, rope = spec.qk_nope_head_dim, spec.qk_rope_head_dim
    if spec.kv_lora_rank is None or nope is None or rope is None or len(shapes) < _ATTENTION_DATA_OPERANDS:
        return None
    q, k, v = shapes[:_ATTENTION_DATA_OPERANDS]
    q_widths = (nope, nope + rope)
    expanded_query = any(q in ((spec.query_tokens, spec.num_q_heads, dim),
                               (spec.query_tokens, spec.num_q_heads * dim)) for dim in q_widths)
    if not expanded_query or len(k) != _KV_3D_RANK or k[-1] not in q_widths:
        return None
    tokens, heads, _ = k
    return tokens > 0 and heads in {spec.num_kv_heads, spec.num_q_heads} and (not v or v == (tokens, heads, nope))


def _explicit_attention_layouts(inputs: tuple[ExpectedTensorLayout, ...]) -> bool:
    return len(inputs) >= _ATTENTION_DATA_OPERANDS and all(
        len(layout.logical_shape) >= _ATTENTION_DATA_OPERANDS for layout in inputs[:_ATTENTION_DATA_OPERANDS]
    )


def _attention_geometry(
    spec: ExpectedAttentionGeometry, inputs: tuple[ExpectedTensorLayout, ...], row: ObservedKernelRecord,
) -> bool:
    """Validate recorded attention Q/K/V operands against ABI layouts or attention geometry."""
    shapes = row.input_shapes or ()
    if not shapes:
        return True
    if (unabsorbed := _unabsorbed_mla_geometry(spec, shapes)) is not None:
        return unabsorbed
    if _explicit_attention_layouts(inputs):
        return _attention_layouts_match(spec, inputs, row)
    if spec.variant == "mla_prolog" or not shapes[0]:
        return True
    q = _tensor_shape(shapes[0], row.input_formats, 0)
    if not q:
        return True
    kv_rank, nope_dim, rope_dim = spec.kv_lora_rank, spec.qk_nope_head_dim, spec.qk_rope_head_dim
    if kv_rank is None or nope_dim is None or rope_dim is None:
        fmt = row.input_formats[0] if row.input_formats else ""
        logical = (prod(q) == spec.query_tokens * spec.num_q_heads * spec.head_dim
                   and _query_heads_match(q, spec, spec.head_dim))
        if not (logical or (inputs and _query_layout_matches(shapes[0], fmt, inputs[0], spec))):
            return False
        if len(shapes) > 1 and shapes[1]:
            k_widths = {spec.head_dim, spec.num_kv_heads * spec.head_dim}
            return _attention_cache_widths_match(shapes, row.input_formats, spec, k_widths)
        return True
    q_widths = {kv_rank, spec.head_dim, nope_dim + rope_dim}
    if q[-1] not in q_widths or prod(q) != spec.query_tokens * spec.num_q_heads * q[-1]:
        return False
    if len(shapes) > 1 and shapes[1]:
        k_widths = q_widths | {kv_rank + rope_dim, nope_dim, rope_dim}
        return _attention_cache_widths_match(shapes, row.input_formats, spec, k_widths)
    return True


def _attention_cache_widths_match(
    shapes: tuple[tuple[int, ...], ...], formats: tuple[str, ...], spec: ExpectedAttentionGeometry, k_widths: set[int],
) -> bool:
    # Without explicit V descriptors, keep the legacy width check on K. Any
    # PA_NZ operand still exposes an independent KV head axis.
    for i, raw in enumerate(shapes[1:_ATTENTION_DATA_OPERANDS], 1):
        if len(raw) == _PAGED_KV_NZ_RANK:
            if not _paged_kv_geometry(raw, spec, _kv_head_dims(spec)):
                return False
        elif i == 1 and raw and _tensor_shape(raw, formats, i)[-1] not in k_widths:
            return False
    return True


def _head_candidates(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    interior_regions: frozenset[str], terminal_head_indices: frozenset[int] | None,
) -> tuple[dict[int, set[int]], set[int]]:
    heads = {i: kernel.matrix for i, kernel in enumerate(predicted) if kernel.family in _HEAD_FAMILIES}
    if not heads:
        return {}, set()
    terminal = set(terminal_head_indices or ())
    # Without structure evidence, a matching token embedding can open a new forward.
    vocab_weights = {(spec.n, spec.k) for spec in heads.values() if spec is not None} if (
        terminal_head_indices is None and len(heads) > 1
    ) else set()
    more_body_work = False
    for j in reversed(range(len(observed))):
        row = observed[j]
        name = _symbol(row.name)
        family = row.family or classify_observed_kernel_signature(row.name, row.kernel_type)[0]
        sampler = name == "_categorical_sample_kernel" or strip_cann_host_api_prefix(name).startswith("multinomial")
        if sampler:
            more_body_work = False
        elif family in _BODY_ANCHORS or row.region_id in interior_regions:
            more_body_work = True
        elif (vocab_weights and family == "embedding" and row.input_shapes and len(row.input_shapes) > 1
              and row.input_shapes[1] and _tensor_shape(row.input_shapes[0], row.input_formats, 0) in vocab_weights):
            more_body_work = False
        elif not more_body_work and (family == "matrix" or family in _HEAD_FAMILIES):
            terminal.add(j)
    candidates: dict[int, set[int]] = {
        i: {j for j in terminal if _head_geometry(spec, observed[j])} if spec is not None else set()
        for i, spec in heads.items()
    }
    reserved = {j for indices in candidates.values() for j in indices}
    return candidates, reserved


def _mc2_inputs(kernel: ExpectedKernelSpec, row: ObservedKernelRecord) -> bool:
    return (kernel.family == "moe_transport" or row.family == "moe_transport"
            or row.collective_kind in _MC2_KINDS or predicted_collective(kernel) in _MC2_KINDS)


def _input_shapes_match(kernel: ExpectedKernelSpec, row: ObservedKernelRecord) -> bool:
    shapes = row.input_shapes
    if shapes is None:
        return False
    if _mc2_inputs(kernel, row):
        # Optional trailing ports may be present or empty. The core ports are positional.
        shapes = shapes[:len(kernel.inputs)]
    return len(shapes) == len(kernel.inputs) and all(
        _shape_matches(shape, row.input_formats[index] if index < len(row.input_formats) else "", layout)
        for index, (shape, layout) in enumerate(zip(shapes, kernel.inputs, strict=True))
    )


def _quant_activation_matches(
    row: ObservedKernelRecord, observed: tuple[int, ...], expected: ExpectedTensorLayout, native: str,
) -> bool:
    fmt = row.input_formats[0] if row.input_formats else ""
    if _shape_matches(observed, fmt, expected):
        return True
    # AscendQuantV2 consumes the attention output with its feature axes flattened.
    return native == "ascendquantv2" and len(observed) == 2 and min(observed) > 0 and any(
        len(shape) > 2 and observed == (shape[0], prod(shape[1:]))
        for shape in (expected.logical_shape, expected.physical_shape)
    )


def _fused_rotary_inputs_match(kernel: ExpectedKernelSpec, row: ObservedKernelRecord) -> bool:
    # The fused variants share the packed QKV tensor and Q RMS weight. The
    # remaining ports differ in ordering and in how rotary positions are passed.
    shapes = row.input_shapes or ()
    count = min(len(shapes), len(kernel.inputs), _FUSED_QKV_ROTARY_SHARED_PORTS)
    return all(
        not shape or _shape_matches(shape, row.input_formats[i] if i < len(row.input_formats) else "", layout)
        for i, (shape, layout) in enumerate(zip(shapes[:count], kernel.inputs[:count], strict=True))
    )


def _native_cache_store_matches(kernel: ExpectedKernelSpec, row: ObservedKernelRecord) -> bool:
    native = _observed_tokens(row, "expansion")
    if _FUSED_LATENT_CACHE_STORE in native:
        return not kernel.inputs or kernel.family == "kv_compress_epilog"
    update_port = next((_CACHE_UPDATE_PORTS[token] for token in native if token in _CACHE_UPDATE_PORTS), None)
    if update_port is None:
        return True
    if kernel.family == "kv_compress_epilog":
        return False
    shapes = row.input_shapes or ()
    if not kernel.inputs or len(shapes) <= update_port or not (payload := shapes[update_port]):
        return True
    # Match the key or scale payload, independently of the cache allocator and graph row padding.
    widths = {prod(shape[1:]) for shape in (kernel.inputs[0].logical_shape, kernel.inputs[0].physical_shape)
              if len(shape) > 1}
    return not widths or prod(payload[1:]) in widths


def _interleave_rope_matches(kernel: ExpectedKernelSpec, row: ObservedKernelRecord) -> bool:
    shapes = row.input_shapes or ()
    # A one-input index rotary leaf declares the entire feature width. The
    # combined MLA rotary leaf carries packed Q and KV operands instead.
    return (len(kernel.inputs) != 1 or not shapes or not shapes[0]
            or len(kernel.inputs[0].logical_shape) < 2
            or _INTERLEAVE_ROPE not in _observed_tokens(row, "expansion")
            or prod(kernel.inputs[0].logical_shape[1:]) == prod(shapes[0][1:]))


def _match_quality(
    kernel: ExpectedKernelSpec, region: str | None, row: ObservedKernelRecord,
    phase: _MatchPhase, kind: ReconciliationCollectiveKind | None, context_parallel: bool,
    *, grouped_epilogue: bool = False,
) -> tuple[int, ...] | None:
    if kernel.capture_window_id and kernel.capture_window_id == row.capture_window_id:
        left_lane, right_lane = _lane(kernel), _lane(row)
        if (left_lane and right_lane and (left_lane != right_lane or _static_task_conflict(kernel, row))
                and row.hccl_wrapper_capture_binding != (kernel.capture_window_id, kernel.stream_id, kernel.task_id)):
            return None
    if ((row.region_id is not None and row.region_id != region)
            or not _compatible_core(kernel.core_type, row.core_type, collective=kind is not None)
            or (row.collective_kind not in (None, kind) and not (context_parallel and row.collective_kind == "pcp_dcp"))
            or (kernel.hccl_group_name and row.hccl_group_name and kernel.hccl_group_name != row.hccl_group_name)
            or (kernel.hccl_group_name and kernel.hccl_group_name == row.hccl_group_name
                and kernel.hccl_op_seq is not None and row.hccl_op_seq is not None
                and kernel.hccl_op_seq != row.hccl_op_seq)
            or (kernel.collective is not None and kernel.collective.group_size > 0
                and row.group_size and kernel.collective.group_size != row.group_size)):
        return None
    head = kernel.family in _HEAD_FAMILIES
    dense_matrix = False
    matrix = kernel.matrix
    operator = _normalized(kernel.aclnn_symbol)
    if ((operator == _PA_CACHE_SCATTER and not _native_cache_store_matches(kernel, row))
            or (operator == _ROTARY_MUL and not _interleave_rope_matches(kernel, row))):
        return None
    fused_slot = None
    if operator == "groupedmatmulv4" or (matrix is not None and matrix.is_grouped):
        native = _observed_tokens(row, "expansion")
        fused_slot = next((_GROUPED_SWIGLU_WEIGHTS[s] for s in native if s in _GROUPED_SWIGLU_WEIGHTS), None)
        if fused_slot is not None and operator == "groupedmatmulv4" and (
            not grouped_epilogue or matrix is None or not matrix.is_grouped
        ):
            return None
    if matrix is not None:
        if matrix.is_grouped:
            if fused_slot is not None:
                if (operator == "groupedmatmulv4" or row.input_shapes) and not _fused_grouped_geometry(matrix, row, fused_slot):
                    return None
            elif not _grouped_geometry(matrix, row):
                return None
        elif not head:
            dense_matrix = True
            if not _dense_matrix_geometry(matrix, kernel.inputs, row):
                return None
    if kernel.attention is not None and not _attention_geometry(kernel.attention, kernel.inputs, row):
        return None
    has_shapes = row.input_shapes is not None and bool(kernel.inputs)
    shapes_match = has_shapes and _input_shapes_match(kernel, row)
    # The activation is shared across epilogue ABIs. Scale and residual descriptors can differ.
    if (has_shapes and row.input_shapes and row.input_shapes[0] and (epilogue := _QUANT_EPILOGUES.get(operator))
            and epilogue in _observed_tokens(row, "expansion")
            and not _quant_activation_matches(row, row.input_shapes[0], kernel.inputs[0], epilogue)):
        return None
    fused_rotary = (
        _symbol(kernel.aclnn_symbol) in FUSED_QKV_ROTARY_KERNELS
        and bool(FUSED_QKV_ROTARY_KERNELS.intersection(_observed_symbols(row)))
    )
    if fused_rotary and phase == "family" and not _fused_rotary_inputs_match(kernel, row):
        return None
    if has_shapes and not shapes_match and (
        (kernel.parent_edge_id and kernel.parent_edge_id == row.parent_edge_id)
        or (kernel.correlation_id and kernel.correlation_id == row.correlation_id)
    ):
        return None
    if phase == "family":
        qkv = (row.input_shapes or ())[:_ATTENTION_DATA_OPERANDS]
        attention = (
            kernel.attention is not None and _explicit_attention_layouts(kernel.inputs)
            and len(qkv) == _ATTENTION_DATA_OPERANDS and all(qkv)
            and any(
                _CANN_API_VERSION.sub("", _normalized(symbol)) == _CANN_API_VERSION.sub("", _normalized(kernel.aclnn_symbol))
                for symbol in _observed_symbols(row)
            )
        )
        if ((has_shapes and not (shapes_match or head or dense_matrix or fused_rotary or attention))
                or (kind is not None and row.collective_kind is None)):
            return None
    return (1, int(phase != "family"), int(has_shapes and shapes_match and phase != "family"),
            *tuple(int(phase == value) for value in _PHASES),
            int(row.region_id is not None), int(kernel.core_type == row.core_type))


def _predicted_moe(kernel: ExpectedKernelSpec) -> bool:
    return (
        kernel.family in _MOE_FAMILIES
        or kernel.spec_kind in {"moe_routing", "moe_dispatch"}
        or (kernel.matrix is not None and kernel.matrix.is_grouped)
        or any(op_id.rsplit(".", 1)[-1] == "router" for op_id in (kernel.occurrence_key[-1], *kernel.source_logical_ids))
    )


def _observed_moe(row: ObservedKernelRecord) -> bool:
    return (
        row.family in _MOE_FAMILIES
        or row.collective_kind in {"mc2_dispatch", "mc2_combine"}
        or classify_observed_kernel_signature(row.name, row.kernel_type)[0] in _MOE_FAMILIES
        or classify_cann_op(row.name, row.kernel_type).family in _CANN_MOE_FAMILIES
        or any(_normalized(label) in {"dispatch", "combine"} for label in (row.name, row.kernel_type))
    )


def dense_moe_mismatch(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
) -> Literal["predicted_moe_observed_dense", "predicted_dense_observed_moe"] | None:
    """Diagnose conflicting rank-local structure when both sides have operator evidence."""
    predicted_moe = any(_predicted_moe(kernel) for kernel in predicted)
    observed_moe = any(_observed_moe(row) for row in observed)
    if predicted_moe and not observed_moe and any(
        row.family == "matrix" or classify_observed_kernel_signature(row.name, row.kernel_type)[0] == "matrix"
        for row in observed
    ):
        return "predicted_moe_observed_dense"
    if observed_moe and not predicted_moe and any(
        kernel.matrix is not None and kernel.family not in _HEAD_FAMILIES
        for kernel in predicted
    ):
        return "predicted_dense_observed_moe"
    return None


@dataclass(frozen=True, slots=True)
class AlignmentOutcome:
    pairs: dict[int, int]
    certifications: dict[int, AlignmentCertification]
    inconsistent: bool
    admissible_count: int | None = None


_Pair = tuple[int, int]
_Kernel = ExpectedKernelSpec | ObservedKernelRecord
_Lane = tuple[str, int, int]
_FifoChannel = tuple[_Lane, _Lane]
_CommChannel = tuple[str, str, str]
_Channel = _FifoChannel | _CommChannel
_Order = tuple[int, int]


def _lane(row: _Kernel) -> _Lane | None:
    if row.capture_window_id and row.device_id >= 0 and row.stream_id >= 0:
        return row.capture_window_id, row.device_id, row.stream_id
    return None


def _static_task_conflict(kernel: ExpectedKernelSpec, row: ObservedKernelRecord) -> bool:
    return kernel.task_id >= 0 and row.task_id >= 0 and kernel.task_id != row.task_id


def _anchor_keys(row: _Kernel) -> Iterable[tuple[object, ...]]:
    if row.capture_window_id and row.stream_id >= 0 and row.task_id >= 0:
        yield "static", row.capture_window_id, row.stream_id, row.task_id
    if isinstance(row, ObservedKernelRecord) and row.hccl_wrapper_capture_binding is not None:
        yield "static", *row.hccl_wrapper_capture_binding
    if row.correlation_id:
        yield "correlation", row.correlation_id
    if row.parent_edge_id:
        yield "parent", row.parent_edge_id
    if row.hccl_group_name and row.hccl_op_seq is not None:
        yield "hccl", row.hccl_group_name, row.hccl_op_seq


def _hard_anchors(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
) -> dict[int, int] | None:
    """Bind unique observed identities and reject contradictory claims."""
    by_key: defaultdict[tuple[object, ...], list[int]] = defaultdict(list)
    for j, row in enumerate(observed):
        for key in _anchor_keys(row):
            if not by_key[key] or by_key[key][-1] != j:
                by_key[key].append(j)
    forced: dict[int, int] = {}
    consumed: dict[int, int] = {}
    for i, kernel in enumerate(predicted):
        for key in _anchor_keys(kernel):
            targets = by_key.get(key, ())
            if kernel.capture_window_id:
                targets = [j for j in targets if observed[j].capture_window_id in ("", kernel.capture_window_id)]
            if key[0] == "static" and kernel.device_id >= 0:
                targets = [j for j in targets if observed[j].device_id in (-1, kernel.device_id)]
            if len(targets) == 1:
                j = targets[0]
                if forced.setdefault(i, j) != j or consumed.setdefault(j, i) != i:
                    return None
    return forced


class _CaptureOrder:
    def __init__(
        self, predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    ) -> None:
        self.predicted = predicted
        self.observed = observed
        self.pred_lanes = tuple(map(_lane, predicted))
        self.obs_lanes = tuple(map(_lane, observed))
        self.has_fifo = any(self.pred_lanes) and any(self.obs_lanes)
        self.pred_pp = tuple(predicted_collective(row) == "pp_p2p" for row in predicted)
        self.has_hccl = (any(self.pred_pp) or any(row.hccl_group_name for row in predicted)) and any(
            row.hccl_group_name and row.hccl_op_seq is not None for row in observed
        )
        self.pred_time = tuple((row.interval_ns[0], i) for i, row in enumerate(predicted))
        self.obs_time = tuple((row.start_ns, j) for j, row in enumerate(observed))
        self.unsequenced = {
            (row.capture_window_id, row.hccl_group_name) for row in predicted if row.hccl_op_seq is None
        }

    def channels(self, i: int, j: int) -> tuple[_Channel, ...]:
        channels: list[_Channel] = []
        if (left := self.pred_lanes[i]) is not None and (right := self.obs_lanes[j]) is not None:
            channels.append((left, right))
        a, b = self.predicted[i], self.observed[j]
        if b.hccl_group_name and b.hccl_op_seq is not None and (
            a.hccl_group_name == b.hccl_group_name
            or (not a.hccl_group_name and self.pred_pp[i] and b.collective_kind == "pp_p2p")
        ):
            channels.append((a.capture_window_id, b.capture_window_id, b.hccl_group_name))
        return tuple(channels)

    def left(self, channel: _Channel, i: int) -> _Order:
        seq = self.predicted[i].hccl_op_seq
        if (len(channel) == 3 and self.predicted[i].hccl_group_name == channel[2]
                and (channel[0], channel[2]) not in self.unsequenced and seq is not None):
            return seq, 0
        return self.pred_time[i]

    def right(self, channel: _Channel, j: int) -> _Order:
        seq = self.observed[j].hccl_op_seq
        return (seq, 0) if len(channel) == 3 and seq is not None else self.obs_time[j]

    def conflict(self, pairs: Mapping[int, int]) -> tuple[_Pair, _Pair] | None:
        lanes: defaultdict[_Channel, list[_Pair]] = defaultdict(list)
        for i, j in pairs.items():
            for channel in self.channels(i, j):
                lanes[channel].append((i, j))
        for channel, members in lanes.items():
            members.sort(key=lambda edge: self.left(channel, edge[0]))
            for a, b in zip(members[:-1], members[1:], strict=True):
                if self.left(channel, a[0]) >= self.left(channel, b[0]) or (
                    self.right(channel, a[1]) >= self.right(channel, b[1])
                ):
                    return a, b
        return None


class _AnchorFences:
    def __init__(self, order: _CaptureOrder, forced: Mapping[int, int]) -> None:
        self.order = order
        self.bounds: defaultdict[_Channel, list[tuple[_Order, _Order]]] = defaultdict(list)
        for i, j in forced.items():
            for channel in order.channels(i, j):
                self.bounds[channel].append((order.left(channel, i), order.right(channel, j)))
        for edges in self.bounds.values():
            edges.sort()

    def allows(self, i: int, j: int) -> bool:
        for channel in self.order.channels(i, j):
            bounds = self.bounds.get(channel)
            if not bounds:
                continue
            left, right = self.order.left(channel, i), self.order.right(channel, j)
            index = bisect_left(bounds, left, key=itemgetter(0))
            if (index and bounds[index - 1][1] >= right) or (
                index < len(bounds) and (bounds[index][0] == left or bounds[index][1] <= right)
            ):
                return False
        return True


class _Buckets(NamedTuple):
    left: list[list[int]]
    right: list[list[int]]
    weights: dict[int, dict[int, int]]
    radix: int


def _bucket_key(
    row: ObservedKernelRecord, head_membership: tuple[int, ...], lane: _Lane | None, static_task: int,
    has_hccl: bool, has_expected_sequences: bool,
) -> tuple[object, ...]:
    return (
        row.name, row.kernel_type, row.region_id, row.core_type, row.family, row.collective_kind,
        row.group_size, row.hccl_group_name, row.input_shapes, row.input_formats, row.input_dtypes,
        row.output_shapes, row.output_formats, head_membership, lane, static_task,
        row.capture_window_id if has_hccl else "", row.hccl_op_seq is not None if has_hccl else False,
        row.hccl_op_seq if has_expected_sequences else None, row.hccl_wrapper_capture_binding,
    )


def _grouped_epilogue_keys(predicted: tuple[ExpectedKernelSpec, ...]) -> set[OccurrenceKey]:
    by_key = {kernel.occurrence_key: kernel for kernel in predicted}
    operators = {key: _normalized(kernel.aclnn_symbol) for key, kernel in by_key.items()}
    swiglu = {"swiglu", "swi_glu", "npu_swiglu", "torch_npu.npu_swiglu"}
    quantized_activations = {
        key for kernel in predicted if operators[kernel.occurrence_key] in _DYNAMIC_QUANT_APIS
        for key in kernel.causal_predecessors if operators.get(key) in swiglu
    }
    fused_quant = {
        (key, matrix.k) for kernel in predicted
        if (matrix := kernel.matrix) is not None and matrix.is_grouped and matrix.k > 0
        for key in kernel.causal_predecessors if operators.get(key) in _DYNAMIC_QUANT_APIS
    }
    grouped = {
        key for kernel in predicted
        if operators[kernel.occurrence_key] in {"swigluquant", "dequantswigluquant"}
        or kernel.occurrence_key in quantized_activations
        for key in kernel.causal_predecessors if operators.get(key) == "groupedmatmulv4"
    }
    # A quant leaf can already contain SwiGLU. The gate and down
    # projections then witness the halving of the feature axis.
    for leaf, down_k in fused_quant:
        quant = by_key[leaf]
        if quant.inputs and quant.inputs[0].logical_shape:
            channels = quant.inputs[0].logical_shape[-1]
            if channels == _SWIGLU_INPUT_BRANCHES * down_k:
                grouped.update(
                    key for key in quant.causal_predecessors if operators.get(key) == "groupedmatmulv4"
                    and (matrix := by_key[key].matrix) is not None and matrix.n == channels
                )
    return grouped


def _candidate_buckets(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    region_ids: Mapping[OccurrenceKey, str | None], interior_regions: frozenset[str],
    order: _CaptureOrder, forced: Mapping[int, int], terminal_head_indices: frozenset[int] | None,
) -> _Buckets | None:
    mismatch = dense_moe_mismatch(predicted, observed)
    heads, reserved = _head_candidates(predicted, observed, interior_regions, terminal_head_indices)
    memberships: defaultdict[int, list[int]] = defaultdict(list)
    for i, indices in heads.items():
        for j in indices:
            memberships[j].append(i)
    right_by_key: dict[tuple[object, ...], int] = {}
    right: list[list[int]] = []
    consumed = set(forced.values())
    static_pred_lanes = {order.pred_lanes[i] for i, row in enumerate(predicted) if row.task_id >= 0} - {None}
    static_obs_lanes = {order.obs_lanes[j] for j, row in enumerate(observed) if row.task_id >= 0} - {None}
    has_expected_sequences = any(row.hccl_op_seq is not None for row in predicted)
    grouped_epilogues = _grouped_epilogue_keys(predicted)
    wrapper_bindings = {row.hccl_wrapper_capture_binding for row in observed if row.hccl_wrapper_capture_binding}
    for j, row in enumerate(observed):
        # Fixed endpoints get their own bucket so anchor validation sees their exact row.
        lane = order.obs_lanes[j]
        key = (j,) if j in consumed else _bucket_key(
            row, tuple(memberships[j]), lane if order.has_fifo else None,
            row.task_id if lane in static_pred_lanes else -1, order.has_hccl, has_expected_sequences,
        )
        bucket = right_by_key.setdefault(key, len(right))
        if bucket == len(right):
            right.append([])
        right[bucket].append(j)

    @cache
    def tokens(name: str, kernel_type: str, family: str | None) -> tuple[tuple[str, ...], ...]:
        row = ObservedKernelRecord(name, kernel_type, None, 0, 0, family=family)
        return tuple(_observed_tokens(row, phase) for phase in _PHASES)

    bucket_indices: defaultdict[tuple[int, str, str | None, int | None], list[int]] = defaultdict(list)
    for bucket, rows in enumerate(right):
        j = rows[0]
        row = observed[j]
        anchor_target = j if j in consumed else None
        for phase_id, phase_tokens in enumerate(tokens(row.name, row.kernel_type, row.family)):
            for token in phase_tokens:
                bucket_indices[phase_id, token, row.region_id, anchor_target].append(bucket)

    radix = min(len(predicted), len(observed)) + 1
    left_by_key: dict[tuple[object, ...], int] = {}
    left: list[list[int]] = []
    weights: dict[int, dict[int, int]] = {}
    for i, kernel in enumerate(predicted):
        if mismatch == "predicted_moe_observed_dense" and _predicted_moe(kernel):
            continue
        if mismatch == "predicted_dense_observed_moe" and kernel.matrix is not None and i not in heads:
            continue
        region = region_ids[kernel.occurrence_key]
        lane = order.pred_lanes[i]
        wrapper_binding = kernel.capture_window_id, kernel.stream_id, kernel.task_id
        grouped_epilogue = kernel.occurrence_key in grouped_epilogues
        key = (i,) if i in forced or i in heads or wrapper_binding in wrapper_bindings else (
            kernel.aclnn_symbol, kernel.family, kernel.core_type, kernel.device_kernel_expansion,
            kernel.inputs, kernel.matrix, kernel.attention, kernel.collective, kernel.spec_kind, region,
            kernel.hccl_group_name, kernel.capture_window_id if order.has_hccl else "", grouped_epilogue,
            lane if order.has_fifo else None, kernel.task_id if lane in static_obs_lanes else -1, kernel.hccl_op_seq,
        )
        bucket = left_by_key.setdefault(key, len(left))
        if bucket < len(left):
            left[bucket].append(i)
            continue
        left.append([i])
        candidates: dict[int, int] = {}
        weights[bucket] = candidates
        kind = predicted_collective(kernel)
        context_parallel = (
            kernel.spec_kind == "collective" and kernel.collective is not None
            and kernel.collective.comm_axis in {"pcp", "dcp"}
        )
        allowed = heads.get(i)
        anchor_target = forced.get(i)
        # A missing singleton is contradictory only when an otherwise eligible
        # row supplies a different concrete task ID on its lane.
        without_task = (
            replace(kernel, task_id=-1)
            if len(predicted) == 1 and anchor_target is None and kernel.task_id >= 0 and lane in static_obs_lanes
            else None
        )
        static_conflict = False
        for phase_id, match_phase in enumerate(_PHASES):
            for token in _predicted_tokens(kernel, match_phase):
                for row_region in ((None, region) if region is not None else (None,)):
                    for other in bucket_indices.get((phase_id, token, row_region, anchor_target), ()):
                        if other in candidates:
                            continue
                        j = right[other][0]
                        if (allowed is None and j in reserved) or (allowed is not None and j not in allowed):
                            continue
                        row = observed[j]
                        quality = _match_quality(
                            kernel, region, row, match_phase, kind, context_parallel, grouped_epilogue=grouped_epilogue,
                        )
                        if quality is None:
                            if (without_task is not None and not static_conflict and order.obs_lanes[j] == lane
                                    and _static_task_conflict(kernel, row)):
                                static_conflict = _match_quality(
                                    without_task, region, row, match_phase, kind, context_parallel,
                                    grouped_epilogue=grouped_epilogue,
                                ) is not None
                            continue
                        score = 0
                        for part in quality:
                            score = score * radix + part
                        candidates[other] = score
        if static_conflict and not candidates:
            return None
    return _Buckets(left, right, weights, radix)


def _components(
    graph: _Buckets, order: _CaptureOrder,
) -> Iterable[tuple[dict[int, dict[int, int]], set[_Channel]]]:
    """Group only candidate competitors and edges sharing a concrete order channel."""
    parent = list(range(len(graph.left) + len(graph.right)))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    by_channel: dict[_Channel, int] = {}
    channels_per_left: dict[int, set[_Channel]] = {}
    for left, edges in graph.weights.items():
        if not edges:
            continue
        leader = root(left)
        channels: set[_Channel] = set()
        for right in edges:
            other = root(len(graph.left) + right)
            parent[other] = leader
            if order.has_fifo or order.has_hccl:
                channels.update(order.channels(graph.left[left][0], graph.right[right][0]))
        channels_per_left[left] = channels
        for channel in channels:
            other = root(by_channel.setdefault(channel, left))
            parent[other] = leader

    weights: defaultdict[int, dict[int, dict[int, int]]] = defaultdict(dict)
    channels_by_component: defaultdict[int, set[_Channel]] = defaultdict(set)
    for left, channels in channels_per_left.items():
        component = root(left)
        weights[component][left] = graph.weights[left]
        channels_by_component[component].update(channels)
    return ((edges, channels_by_component[key]) for key, edges in weights.items())


@dataclass(slots=True)
class _Arc:
    target: int
    reverse: int
    capacity: int
    weight: int


def _maximum_flow(
    weights: Mapping[int, Mapping[int, int]], left_size: Mapping[int, int], right_size: Mapping[int, int],
) -> tuple[tuple[int, int], dict[_Pair, tuple[int, _Arc]], list[list[_Arc]]]:
    """Maximum cardinality and then maximum quality via residual augmenting paths."""
    source, sink = 0, 1
    left = {i: node for node, i in enumerate(left_size, 2)}
    right = {j: node for node, j in enumerate(right_size, 2 + len(left))}
    residual: list[list[_Arc]] = [[] for _ in range(2 + len(left) + len(right))]

    def add(a: int, b: int, capacity: int, score: int = 0) -> _Arc:
        arc = _Arc(b, len(residual[b]), capacity, score)
        residual[b].append(_Arc(a, len(residual[a]), 0, -score))
        residual[a].append(arc)
        return arc

    for i, node in left.items():
        add(source, node, left_size[i])
    for j, node in right.items():
        add(node, sink, right_size[j])
    arcs = {
        (i, j): (left[i], add(left[i], right[j], min(left_size[i], right_size[j]), weight))
        for i, edges in weights.items() for j, weight in edges.items()
    }

    cardinality = score = 0
    while True:
        distance, predecessor = _residual_distances(residual, (source,))
        gain = distance[sink]
        if gain is None:
            return (cardinality, score), arcs, residual
        path = []
        node = sink
        while node != source:
            parent, index = predecessor[node]
            edge = residual[parent][index]
            path.append(edge)
            node = parent
        amount = min(edge.capacity for edge in path)
        for edge in path:
            edge.capacity -= amount
            residual[edge.target][edge.reverse].capacity += amount
        cardinality += amount
        score += amount * gain


def _residual_distances(
    graph: list[list[_Arc]], starts: Iterable[int],
) -> tuple[list[int | None], list[tuple[int, int]]]:
    """Longest residual distances. An optimal flow has no positive residual cycle."""
    queue = deque(starts)
    queued = set(queue)
    distance: list[int | None] = [0 if i in queued else None for i in range(len(graph))]
    predecessor = [(-1, -1)] * len(graph)
    while queue:
        node = queue.popleft()
        queued.remove(node)
        start = distance[node]
        assert start is not None
        for index, arc in enumerate(graph[node]):
            target = arc.target
            if arc.capacity <= 0:
                continue
            proposed = start + arc.weight
            previous = distance[target]
            if previous is None or proposed > previous:
                distance[target] = proposed
                predecessor[target] = node, index
                if target not in queued:
                    queue.append(target)
                    queued.add(target)
    return distance, predecessor


def _bucket_solution(
    weights: Mapping[int, Mapping[int, int]], left: Mapping[int, list[int]], right: Mapping[int, list[int]],
    *, certify: bool = True,
) -> tuple[tuple[int, int], dict[int, int], dict[int, AlignmentCertification]]:
    """Classify isolated edges and use residual cycles to identify score ties."""
    if len(left) == len(right) == 1 and any(weights.values()):
        (i, rows), = left.items()
        (j, slots), = right.items()
        count = min(len(rows), len(slots))
        pairs = dict(zip(rows[:count], slots[:count], strict=True))
        certification: AlignmentCertification = (
            "anchor_certified" if len(rows) == len(slots) == 1 else "ambiguous_alternative"
        )
        return (len(pairs), len(pairs) * weights[i][j]), pairs, dict.fromkeys(pairs, certification)

    optimum, arcs, residual = _maximum_flow(
        weights, {i: len(rows) for i, rows in left.items()}, {j: len(rows) for j, rows in right.items()},
    )
    p_iter = {i: iter(rows) for i, rows in left.items()}
    o_iter = {j: iter(rows) for j, rows in right.items()}
    pairs = {}
    certifications: dict[int, AlignmentCertification] = {}
    potentials: list[int | None] | None = None
    incoming = Counter(j for choices in weights.values() for j in choices) if certify else Counter()

    def tight(node: int, arc: _Arc) -> bool:
        assert potentials is not None
        distance = potentials[node]
        return distance is not None and potentials[arc.target] == distance + arc.weight

    for (i, j), (node, arc) in arcs.items():
        reverse = residual[arc.target][arc.reverse]
        count = reverse.capacity
        if not count:
            continue
        if not certify:
            certification = "unmatched"
        elif len(left[i]) > 1 or len(right[j]) > 1:
            certification = "ambiguous_alternative"  # Interchanging equivalent occurrences preserves the score.
        elif len(weights[i]) == incoming[j] == 1:
            certification = "anchor_certified"
        else:
            if potentials is None:
                potentials, _ = _residual_distances(residual, range(len(residual)))
            certification = (
                "ambiguous_alternative" if tight(arc.target, reverse) and _reachable(residual, node, arc.target, tight)
                else "diagnostic_best_fit"
            )
        for _ in range(count):
            p, o = next(p_iter[i]), next(o_iter[j])
            pairs[p] = o
            certifications[p] = certification
    return optimum, pairs, certifications


def _reachable(
    graph: list[list[_Arc]], start: int, end: int, allowed: Callable[[int, _Arc], bool] | None = None,
) -> bool:
    seen = {start}
    pending = [start]
    while pending:
        node = pending.pop()
        for arc in graph[node]:
            if arc.capacity > 0 and arc.target not in seen and (allowed is None or allowed(node, arc)):
                if arc.target == end:
                    return True
                seen.add(arc.target)
                pending.append(arc.target)
    return False


def _chain_pass(
    edges: list[tuple[_Pair, int]], order: _CaptureOrder, channel: _Channel, *, reverse: bool = False,
) -> tuple[dict[_Pair, int], dict[_Pair, _Pair], _Pair]:
    """Score chains ending at each edge in either direction using a Fenwick tree."""
    right_keys = sorted({order.right(channel, j) for (_, j), _ in edges}, reverse=reverse)
    ranks = {key: k for k, key in enumerate(right_keys, 1)}
    empty = (-1, -1)
    tree = [empty] * (len(ranks) + 1)
    scores = {empty: 0}
    predecessors: dict[_Pair, _Pair] = {}

    def before(position: int) -> _Pair:
        best = empty
        while position:
            other = tree[position]
            if scores[other] > scores[best]:
                best = other
            position -= position & -position
        return best

    def by_left(entry: tuple[_Pair, int]) -> _Order:
        return order.left(channel, entry[0][0])

    for _, choices in groupby(sorted(edges, key=by_left, reverse=reverse), key=by_left):
        updates = []
        for edge, weight in choices:
            position = ranks[order.right(channel, edge[1])]
            prior = before(position - 1)
            scores[edge] = scores[prior] + weight
            predecessors[edge] = prior
            updates.append((position, edge))
        for position, edge in updates:
            while position < len(tree) and scores[edge] > scores[tree[position]]:
                tree[position] = edge
                position += position & -position
    return scores, predecessors, before(len(ranks))


def _chain_solution(
    weights: Mapping[int, Mapping[int, int]], order: _CaptureOrder, channel: _Channel, cardinality_unit: int,
) -> tuple[dict[int, int], dict[int, AlignmentCertification]]:
    edges = [((i, j), score) for i, choices in weights.items() for j, score in choices.items()]
    forward, predecessor, last = _chain_pass(edges, order, channel)
    backward, _, _ = _chain_pass(edges, order, channel, reverse=True)
    best = forward[last]
    score_slots: Counter[int] = Counter()
    for edge, weight in edges:
        combined = forward[edge] + backward[edge] - weight
        # Every optimal chain has exactly one edge at each forward rank.
        if combined == best:
            score_slots[forward[edge] // cardinality_unit] += 1
    pairs = {}
    certifications: dict[int, AlignmentCertification] = {}
    while last[0] >= 0:
        i, j = last
        pairs[i] = j
        slot = forward[last] // cardinality_unit
        certifications[i] = "diagnostic_best_fit" if score_slots[slot] == 1 else "ambiguous_alternative"
        last = predecessor[last]
    return pairs, certifications


def _ordered_optimum(
    weights: Mapping[int, Mapping[int, int]], order: _CaptureOrder, forbidden: frozenset[_Pair] = frozenset(),
    minimum_count: int = 0,
) -> tuple[tuple[int, int], dict[int, int]]:
    """Resolve intersecting order channels by branching on an actual violated constraint."""
    best, result = (0, 0), {}
    pending = [forbidden]
    seen = {forbidden}
    while pending:
        excluded = pending.pop()
        choices = {i: {j: weight for j, weight in options.items() if (i, j) not in excluded}
                   for i, options in weights.items()}
        upper_bound, pairs, _ = _bucket_solution(
            choices, {i: [i] for i in choices}, {j: [j] for options in choices.values() for j in options},
            certify=False,
        )
        if upper_bound <= best or upper_bound[0] < minimum_count:
            continue
        conflict = order.conflict(pairs)
        if conflict is None:
            best, result = upper_bound, pairs
            continue
        # Every feasible matching must omit at least one of the two crossing edges.
        for edge in reversed(conflict):
            problem = excluded | {edge}
            if problem not in seen:
                seen.add(problem)
                pending.append(problem)
    return best, result


def _chain_band(
    a: list[int], b: list[int], candidates: Callable[[int, int], int | None],
) -> dict[int, dict[int, int]]:
    """Use a feasible chain to bound how far any maximum chain can skip."""
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    position = matched = 0
    for item in shorter:
        while position < len(longer):
            other = longer[position]
            position += 1
            i, j = (item, other) if shorter is a else (other, item)
            if candidates(i, j) is not None:
                matched += 1
                break
        else:
            break
    if matched < len(shorter):
        count = len(shorter)
        matched = max(matched, sum(candidates(i, j) is not None for i, j in zip(a[:count], b[:count], strict=True)))
    missing_pred, extra_obs = len(a) - matched, len(b) - matched
    return {
        i: {j: score for j in b[max(0, offset - missing_pred):offset + extra_obs + 1]
            if (score := candidates(i, j)) is not None}
        for offset, i in enumerate(a)
    }


def _chain_blockers(
    extents: list[tuple[_Order, _Order, _Order]], matches: Mapping[_Order, tuple[_Order, int]],
) -> set[int]:
    """Find selected edges blocked by candidate extents sorted in left order."""
    blocked: set[int] = set()
    previous: _Order | None = None
    for left, low, high in extents:
        if (match := matches.get(left)) is not None:
            right, i = match
            if low != right or high != right or (previous is not None and previous >= right):
                blocked.add(i)
        previous = high if previous is None else max(previous, high)
    following: _Order | None = None
    for left, low, _ in reversed(extents):
        if (match := matches.get(left)) is not None and following is not None and following <= match[0]:
            blocked.add(match[1])
        following = low if following is None else min(following, low)
    return blocked


def _ordered_blockers(
    weights: Mapping[int, Mapping[int, int]], pairs: Mapping[int, int], order: _CaptureOrder,
) -> set[int]:
    incoming = Counter(j for choices in weights.values() for j in choices)
    blocked = {i for i, j in pairs.items() if len(weights[i]) > 1 or incoming[j] > 1}
    matches: defaultdict[_Channel, dict[_Order, tuple[_Order, int]]] = defaultdict(dict)
    for i, j in pairs.items():
        if i not in blocked:
            for channel in order.channels(i, j):
                matches[channel][order.left(channel, i)] = order.right(channel, j), i
    if matches:
        extents: defaultdict[_Channel, list[tuple[_Order, _Order, _Order]]] = defaultdict(list)
        for i, choices in weights.items():
            for j in choices:
                for channel in order.channels(i, j):
                    if channel in matches:
                        right = order.right(channel, j)
                        extents[channel].append((order.left(channel, i), right, right))
        for channel, entries in extents.items():
            blocked.update(_chain_blockers(sorted(entries), matches[channel]))
    return blocked


def _distinct_chain_solution(
    graph: _Buckets, weights: Mapping[int, Mapping[int, int]], left: Mapping[int, list[int]],
    right: Mapping[int, list[int]], order: _CaptureOrder, channel: _Channel, fences: _AnchorFences,
) -> tuple[dict[int, int], dict[int, AlignmentCertification]] | None:
    p_groups = {i: group for group, rows in left.items() for i in rows}
    o_groups = {j: group for group, rows in right.items() for j in rows}
    p_keys = {i: order.left(channel, i) for i in p_groups}
    o_keys = {j: order.right(channel, j) for j in o_groups}
    if len(set(p_keys.values())) != len(p_keys) or len(set(o_keys.values())) != len(o_keys):
        return None
    a = sorted(p_groups, key=p_keys.__getitem__)
    b = sorted(o_groups, key=o_keys.__getitem__)
    count = min(len(a), len(b))
    zipped = dict(zip(a[:count], b[:count], strict=True))
    bounds = fences.bounds.get(channel, ())
    if len(left) == len(right) == 1 and not bounds:
        certification: AlignmentCertification = "ambiguous_alternative"
        if len(a) == len(b):
            certification = "anchor_certified" if count == 1 else "diagnostic_best_fit"
        return zipped, dict.fromkeys(zipped, certification)

    # Each anchor splits the chain into independent intervals of admissible edges.
    def sections(keys: Mapping[int, _Order], cuts: tuple[_Order, ...]) -> dict[int, int]:
        result = {}
        for index, key in keys.items():
            section = bisect_left(cuts, key)
            if section == len(cuts) or cuts[section] != key:
                result[index] = section
        return result

    p_sections = sections(p_keys, tuple(anchor[0] for anchor in bounds))
    o_sections = sections(o_keys, tuple(anchor[1] for anchor in bounds))

    def candidate(i: int, j: int) -> int | None:
        section = p_sections.get(i)
        if section is not None and section == o_sections.get(j):
            return weights[p_groups[i]].get(o_groups[j])
        return None

    if len(a) == len(b) and all(candidate(i, j) is not None for i, j in zipped.items()):
        pairs = zipped
        certifications: dict[int, AlignmentCertification] = dict.fromkeys(pairs, "diagnostic_best_fit")
    else:
        pairs, certifications = _chain_solution(
            _chain_band(a, b, candidate), order, channel, graph.radix ** (len(_PHASES) + 4),
        )

    # Use the full candidate buckets here. The scoring band can omit edges that
    # still compete with a selected edge in a smaller inclusion-maximal history.
    right_extents: dict[tuple[int, int], tuple[_Order, _Order]] = {}
    for j in b:
        if (section := o_sections.get(j)) is not None:
            key = o_keys[j]
            bucket = o_groups[j], section
            previous = right_extents.get(bucket)
            right_extents[bucket] = (key if previous is None else previous[0], key)

    @cache
    def extent(group: int, section: int) -> tuple[_Order, _Order] | None:
        available = [right_extents[bucket, section] for bucket in weights[group] if (bucket, section) in right_extents]
        if available:
            return min(map(itemgetter(0), available)), max(map(itemgetter(1), available))
        return None

    extents = [(p_keys[i], *edge_extent) for i in a if (section := p_sections.get(i)) is not None
               and (edge_extent := extent(p_groups[i], section)) is not None]
    blocked = _chain_blockers(extents, {p_keys[i]: (o_keys[j], i) for i, j in pairs.items()})
    for i in pairs.keys() - blocked:
        certifications[i] = "anchor_certified"
    return pairs, certifications


def _ordered_solution(
    graph: _Buckets, weights: dict[int, dict[int, int]], left: Mapping[int, list[int]],
    right: Mapping[int, list[int]], order: _CaptureOrder, channels: set[_Channel], fences: _AnchorFences,
) -> tuple[dict[int, int], dict[int, AlignmentCertification]]:
    channel = next(iter(channels)) if len(channels) == 1 else None
    single_chain = channel is not None and all(
        channel in order.channels(left[i][0], right[j][0])
        for i, choices in weights.items() for j in choices
    )
    if single_chain and channel is not None:
        distinct = _distinct_chain_solution(graph, weights, left, right, order, channel, fences)
        if distinct is not None:
            return distinct
    expanded = {
        i: {j: weight for rb, weight in choices.items() for j in right[rb] if fences.allows(i, j)}
        for lb, choices in weights.items() for i in left[lb]
    }
    if single_chain and channel is not None:
        chain_pairs, chain_certifications = _chain_solution(expanded, order, channel, graph.radix ** (len(_PHASES) + 4))
        for i in chain_pairs.keys() - _ordered_blockers(expanded, chain_pairs, order):
            chain_certifications[i] = "anchor_certified"
        return chain_pairs, chain_certifications
    unique_pairs = {i: next(iter(choices)) for i, choices in expanded.items() if len(choices) == 1}
    if (len(unique_pairs) == sum(bool(choices) for choices in expanded.values())
            and len(set(unique_pairs.values())) == len(unique_pairs) and order.conflict(unique_pairs) is None):
        return unique_pairs, dict.fromkeys(unique_pairs, "anchor_certified")
    best, pairs = _ordered_optimum(expanded, order)
    certifications: dict[int, AlignmentCertification] = dict.fromkeys(pairs, "anchor_certified")
    for i in _ordered_blockers(expanded, pairs, order):
        without, _ = _ordered_optimum(expanded, order, frozenset({(i, pairs[i])}), minimum_count=best[0])
        certifications[i] = "ambiguous_alternative" if without == best else "diagnostic_best_fit"
    return pairs, certifications


def align_kernels_entailed(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    region_ids: Mapping[OccurrenceKey, str | None], *, interior_regions: frozenset[str] = frozenset(),
    terminal_head_indices: frozenset[int] | None = None,
) -> AlignmentOutcome:
    """Score admissible matches and certify edges shared by all inclusion-maximal histories.

    Terminal head indices from capture structure refer to positions in ``observed``.
    """
    def inconsistent() -> AlignmentOutcome:
        return AlignmentOutcome({}, dict.fromkeys(range(len(predicted)), "inconsistent_capture_evidence"), True, 0)

    order = _CaptureOrder(predicted, observed)
    forced = _hard_anchors(predicted, observed)
    if forced is None or order.conflict(forced) is not None:
        return inconsistent()
    graph = _candidate_buckets(predicted, observed, region_ids, interior_regions, order, forced, terminal_head_indices)
    if graph is None:
        return inconsistent()
    for i, choices in graph.weights.items():
        if graph.left[i][0] in forced and not choices:
            return inconsistent()
    if len(forced) != sum(rows[0] in forced for rows in graph.left):
        return inconsistent()
    weights = {i: choices for i, choices in graph.weights.items() if graph.left[i][0] not in forced}
    graph = graph._replace(weights=weights)
    fences = _AnchorFences(order, forced)
    # A legal edge that conflicts with a selected pair can be extended to a
    # maximal history omitting that pair. With no blocker, the pair can be
    # added to any history that omits it, so that history is not maximal.
    pairs = dict(forced)
    certifications: dict[int, AlignmentCertification] = dict.fromkeys(range(len(predicted)), "unmatched")
    certifications.update(dict.fromkeys(forced, "anchor_certified"))
    for weights, channels in _components(graph, order):
        left = {i: graph.left[i] for i in weights}
        right = {j: graph.right[j] for choices in weights.values() for j in choices}
        if channels:
            matched, certified = _ordered_solution(graph, weights, left, right, order, channels, fences)
        else:
            _, matched, certified = _bucket_solution(weights, left, right)
        pairs.update(matched)
        certifications.update(certified)
    return AlignmentOutcome(pairs, certifications, False)


def align_kernels(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    region_ids: Mapping[OccurrenceKey, str | None], *, interior_regions: frozenset[str] = frozenset(),
    terminal_head_indices: frozenset[int] | None = None,
) -> dict[int, int]:
    """Return the best admissible matching for callers that only need its pairs."""
    return align_kernels_entailed(
        predicted, observed, region_ids, interior_regions=interior_regions, terminal_head_indices=terminal_head_indices,
    ).pairs


def _hbm_times(
    read_bytes: float, write_bytes: float, read_gbps: float, write_gbps: float, alpha: float,
) -> tuple[float, float, float]:
    read = read_bytes / (read_gbps * _BYTES_PER_US_PER_GBPS)
    write = write_bytes / (write_gbps * _BYTES_PER_US_PER_GBPS)
    return read, write, hbm_service_time(read, write, alpha)


def coupled_hbm_mbu(
    read_bytes: float, write_bytes: float, duration_us: float, read_gbps: float, write_gbps: float, alpha: float,
) -> float:
    """Utilization from post-L2 directional DRAM bytes and decimal GB/s peaks."""
    service_us = _hbm_times(read_bytes, write_bytes, read_gbps, write_gbps, alpha)[2]
    return service_us / duration_us if duration_us else 0.0


def _observed_mbu(
    predicted: ExpectedKernelSpec, duration_us: float, hardware: ExpectedHardwareProfile,
) -> float | None:
    """Use executed post-L2 bytes and a resolved directional bus at the measured duration."""
    if predicted.traffic_basis != "executed_leaf":
        return None
    read, write, alpha = hardware.hbm_read_gbps, hardware.hbm_write_gbps, hardware.hbm_rw_alpha
    if read is None or write is None or alpha is None:
        return None
    if not (isfinite(read) and read > 0 and isfinite(write) and write > 0 and 0 <= alpha <= MAX_HBM_RW_ALPHA):
        return None
    return coupled_hbm_mbu(predicted.hbm_read_bytes, predicted.hbm_write_bytes, duration_us, read, write, alpha)


class _PredictedOpFields(TypedDict):
    pred_core_type: ReconciliationCoreType
    pred_duration_us: float
    pred_l_star_us: float
    pred_mfu: float
    pred_mbu: float
    pred_bound_type: ReconciliationBoundType
    pred_duration_ns: int
    pred_block_num: int | None
    pred_mix_block_num: int | None


def compare_op(
    pred: ExpectedKernelSpec, obs: ObservedKernelRecord | None, region: str, hardware: ExpectedHardwareProfile,
    *, alignment_certification: AlignmentCertification = "unmatched",
) -> Layer1OpDiff:
    pred_start, pred_end = pred.interval_ns
    base: _PredictedOpFields = dict(
        pred_core_type=pred.core_type, pred_duration_us=pred.duration_us, pred_l_star_us=pred.l_star_us,
        pred_mfu=pred.mfu, pred_mbu=pred.mbu, pred_bound_type=pred.bound_type, pred_duration_ns=pred_end - pred_start,
        pred_block_num=pred.pred_block_num, pred_mix_block_num=pred.pred_mix_block_num,
    )
    if obs is None:
        return Layer1OpDiff(pred.occurrence_key, region, pred.family, pred.aclnn_symbol, None, None,
                            "missing_in_silicon", **base, alignment_certification=alignment_certification)
    ape, bias = error_percent(pred.duration_us, obs.duration_us)
    differences = []
    if obs.input_shapes is not None and pred.inputs and not _input_shapes_match(pred, obs):
        differences.append("input_shapes")
    if obs.core_type is not None and obs.core_type != pred.core_type:
        differences.append("accelerator_core")
    if obs.input_formats and len(obs.input_formats) == len(pred.inputs) and any(
        format_name.upper() != layout.storage_format.upper()
        for format_name, layout in zip(obs.input_formats, pred.inputs, strict=True)
    ):
        differences.append("input_formats")
    if obs.input_dtypes and len(obs.input_dtypes) == len(pred.inputs) and any(
        dtype.casefold() != layout.dtype.casefold()
        for dtype, layout in zip(obs.input_dtypes, pred.inputs, strict=True)
    ):
        differences.append("input_dtypes")
    repro_cmd = None
    if obs.source_row_index is not None and obs.source_filename and PurePath(obs.source_filename).name == obs.source_filename:
        repro_cmd = shell_join(("mindie", "profiler", "repro-op", "--from-trace", obs.source_filename,
                                "--occurrence-index", str(obs.source_row_index), "--hardware", hardware.sku_id))
    pipe, bound = classify_observed_pmu_bottleneck(obs)
    # The predicted AIC bucket includes Fixpipe service in the roofline.
    compatible_bound = "aic" if pipe == "aic_fixpipe" else bound
    obs_start, obs_end = obs.interval_ns
    return Layer1OpDiff(
        pred.occurrence_key, region, pred.family, pred.aclnn_symbol, obs.name, obs.kernel_type, "matched",
        **base, obs_core_type=obs.core_type, obs_duration_us=obs.duration_us, obs_wait_time_us=obs.wait_us,
        obs_duration_ns=obs_end - obs_start,
        ratio_obs_over_pred=obs.duration_us / pred.duration_us if pred.duration_us else None,
        ape_pct=ape, signed_bias_pct=bias,
        obs_mfu=pred.mfu * pred.duration_us / obs.duration_us if obs.duration_us else None,
        obs_mbu=_observed_mbu(pred, obs.duration_us, hardware) if obs.duration_us else None,
        obs_bound_type=bound, obs_dominant_pipe=pipe,
        obs_block_num=obs.pmu.blocks if obs.pmu is not None else None,
        obs_mix_block_num=obs.pmu.mix_blocks if obs.pmu is not None else None,
        pipe_bottleneck_match=pred.bound_type == compatible_bound if pipe is not None else None,
        l_star_floor_breach=obs.duration_us < pred.l_star_us * _L_STAR_FLOOR_FRACTION,
        abi_diff=tuple(differences), one_click_repro_cmd=repro_cmd, communication=obs.collective_kind is not None,
        alignment_certification=alignment_certification,
        fuzzy_match=not any(
            set(_predicted_tokens(pred, phase)).intersection(_observed_tokens(obs, phase))
            for phase in ("exact", "normalized", "expansion")
        ),
    )


def extra_op(
    obs: ObservedKernelRecord, region: str, *, alignment_certification: AlignmentCertification = "unmatched",
) -> Layer1OpDiff:
    start, end = obs.interval_ns
    pipe, bound = classify_observed_pmu_bottleneck(obs)
    return Layer1OpDiff(None, region, obs.family or "unmapped_extra", None, obs.name, obs.kernel_type,
                        "extra_in_silicon", obs_core_type=obs.core_type, obs_duration_us=obs.duration_us,
                        obs_wait_time_us=obs.wait_us, obs_duration_ns=end - start,
                        obs_bound_type=bound, obs_dominant_pipe=pipe,
                        obs_block_num=obs.pmu.blocks if obs.pmu is not None else None,
                        obs_mix_block_num=obs.pmu.mix_blocks if obs.pmu is not None else None,
                        communication=obs.collective_kind is not None, alignment_certification=alignment_certification)
