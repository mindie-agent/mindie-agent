# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Lower dense FIA and quantized GQA into data movement and compute stages."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, isfinite
from typing import Literal, Protocol, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.cann_attention_mla import (
    TEMPLATES as CANN_ATTENTION_TEMPLATES,
)
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
)
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    PagedAttentionParams,
    VectorNormKernelSpec,
    attention_matrix_work,
    rms_work,
)
from mindie_agent.sim.ir.op_enums import (
    AttentionStage,
    DeviceArch,
    OperandName,
    QuantizedAttention,
    TransferPipe,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalPort,
    ScaleFormat,
)
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.operators.triton import (
    ATTENTION_TRITON_KERNELS,
    TRITON_BUFFER_FEATURE_FLAGS,
    evaluate_triton_program,
    triton_program_for_op,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from ..matrix.dense_leaf import fixpipe_transfer_rate, matrix_copy_rate, matrix_load_cap
from .fia import (
    _CUBE_FRACTAL,
    _FIA_FP8_CACHE,
    _FIA_GQA_WIDTH,
    _FIA_TILE,
    _FP32_BYTES,
    _GATHER_IMPLEMENTATION,
    _INDEX_BYTES,
    _MS_PER_S,
    _MX_QUANT_OPS_PER_VALUE,
    _NS_PER_MS,
    _PAGED,
    _QFA_IMPLEMENTATIONS,
    _QFA_SCALE_GROUP,
    _align,
    _ceil_div,
    _fia_precision,
    _fia_program,
    _operand_port,
    _total,
)
from .fia import _strided_kv_rate as _strided_kv_rate
from .fia import gqa_l0c_to_ub_legal as gqa_l0c_to_ub_legal
from .fia import qfa_query_scale as qfa_query_scale
from .tiling import (
    SparseTiles,
    selected_widths,
    sparse_tiles,
)

FIA_ABI = cann_symbols.FusedInferAttentionScore
_ATTENTION_TRITON_IDS = frozenset(kernel.value for kernel in ATTENTION_TRITON_KERNELS)
FIA_V3_ABI = next(template.abi_id for template in CANN_ATTENTION_TEMPLATES
                  if "FusedInferAttentionScoreV3" in template.aliases)
FIA_ABIS = frozenset({FIA_ABI, FIA_V3_ABI})
GBSA_ABI = cann_symbols.GenericBlockSparseAttention
_GBSA_CUBE_PIPES: tuple[PipeName, ...] = ("aic", "mte1", "fixpipe")
_GBSA_SELECTION_MIN_RANK = 2
_GBSA_QSA_POOL_RATIO = 4
_GBSA_QSA_RESIDUAL_SLOTS = _GBSA_QSA_POOL_RATIO - 1
_GBSA_Q1_HEAD_SPLIT_FACTOR = 2
_GBSA_Q1_SPLIT_HEADS = 16
_GBSA_Q1_SPLIT_TOPK = 4
_GBSA_WORKSPACE_BLOCK_ELEMS = 131_072
_GBSA_WORKSPACE_FP32_SLOTS = 3
_GBSA_TRIPLE_BUFFERS = 3
_GBSA_GM_HANDOFF_SYNC_WEIGHT = 0.5
C8_ABI = cann_symbols.KvQuantSparseFlashAttentionV2
C8_V1_ABI = cann_symbols.KvQuantSparseFlashAttention
C8_CANN_OPERATOR_ABI = cann_symbols.KvQuantSparseFlashAttentionVllm
SFA_V1_ABI = cann_symbols.SparseFlashAttention
NOPE_ABI = cann_symbols.SparseFlashMla
MINDIE_V1_ABI = "mindie_sd.block_sparse_attention_v1"
MINDIE_V2_ABI = "mindie_sd.block_sparse_attention_v2"
MINDIE_V3_ABI = "mindie_sd.block_sparse_attention_v3"
MINDIE_ABIS = frozenset({MINDIE_V1_ABI, MINDIE_V2_ABI, MINDIE_V3_ABI})
SUPPORTED_ABIS = frozenset({
    GBSA_ABI, C8_ABI, C8_V1_ABI, C8_CANN_OPERATOR_ABI, SFA_V1_ABI, NOPE_ABI,
}) | FIA_ABIS | MINDIE_ABIS
QUANT_MODE_BF16 = 0
QUANT_MODE_INT8_C8 = 1
QUANT_MODE_MINDIE_FP8 = 1
QUANT_MODE_MXFP4_OCP = 2
QUANT_MODE_MXFP4_CX = 3
QUANT_MODE_TQ4 = 3
QUANT_MODE_FP8_C8 = 5
QUANT_MODE_MXFP8 = 6
SUPPORTED_QUANT_MODES = frozenset({
    QUANT_MODE_BF16, QUANT_MODE_INT8_C8, QUANT_MODE_MXFP4_OCP, QUANT_MODE_TQ4,
    QUANT_MODE_FP8_C8, QUANT_MODE_MXFP8,
})
C8_UPSTREAM_MODES = frozenset({QUANT_MODE_INT8_C8, QUANT_MODE_FP8_C8})
MINDIE_V3_MODES = frozenset({
    QUANT_MODE_BF16, QUANT_MODE_MINDIE_FP8, QUANT_MODE_MXFP4_OCP, QUANT_MODE_MXFP4_CX,
})
SFA_V1_MODES = frozenset({QUANT_MODE_BF16})
TOKEN_MAJOR_LAYOUTS = frozenset({"BSH", "BSND", "PA_BLK_BSND", "TND"})
PAGED_LAYOUTS = frozenset({"PA_BLK_BSND", "PA_BLK_BHSD"})
KV_LAYOUTS = TOKEN_MAJOR_LAYOUTS | {"BNSD", "PA_BLK_BHSD"}
RECTANGULAR_SEQUENCE_LAYOUTS = frozenset({"BSND", "BNSD", "BSH", "PA_BLK_BSND"})
FIA_TILE = 128


def unmodeled(code: str, detail: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(
        capability="attention", entry="operators.attention.build", code=code, message=detail,
        hints=({"schema": "mindie-unmodeled-structure-hint/1", "mechanism": "attention",
                "required": detail},),
    )


COMPLETE_KV_SPARSE_PREFILL = "complete_kv_sparse_prefill"


@runtime_checkable
class _ContextParallelPlan(Protocol):
    @property
    def phase(self) -> str: ...

    @property
    def case(self) -> str: ...


@dataclass(frozen=True, slots=True)
class _AttentionContractFields:
    query_tokens: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    selected_tokens: int | None = None
    sequences: tuple[tuple[int, int], ...] = ()
    phase: str = "decode"
    causal: bool = False
    window_size: int = 0
    kv_layout: str = "BSH"
    quant_mode: int = QUANT_MODE_BF16
    abi: str = FIA_ABI
    block_size: int = FIA_TILE
    splits: int = 1
    return_lse: bool = False
    batch_size: int = 1
    shared_prefix: bool = False
    precompute_scale_addr: bool = False
    ssmax: bool = False
    metadata_reuse: bool = False
    panel_mode: str = "shipping"
    cp_plan: _ContextParallelPlan | tuple[_ContextParallelPlan, ...] | None = None
    selection_lists: tuple[tuple[int, ...], ...] = ()
    fia_template: FiaPanelPlan | None = None
    kv_tensor_id: str = ""
    kv_version: int = 0
    query_block_size: int | None = None
    dst_type_max: float = 0.0
    block_table: tuple[tuple[int, ...], ...] = ()
    sequence_query_spans: tuple[tuple[tuple[int, int], ...], ...] = ()


def _attention_table(
    block_table: tuple[tuple[int, ...], ...] | tuple[int, ...], abi: str, kv_layout: str,
) -> tuple[tuple[int, ...], ...]:
    rows: tuple[int | tuple[int, ...], ...] = tuple(block_table or ())
    normalized_table: list[tuple[int, ...]] = []
    try:
        if rows and type(rows[0]) is int:
            flat: list[int] = []
            for block in rows:
                if type(block) is not int:
                    raise ModelingError("attention_fia_block_table_invalid")
                flat.append(block)
            normalized_table.append(tuple(flat))
        else:
            for row in rows:
                if isinstance(row, int):
                    raise ModelingError("attention_fia_block_table_invalid")
                normalized_table.append(tuple(row))
    except TypeError as exc:
        raise ModelingError("attention_fia_block_table_invalid") from exc
    table = tuple(normalized_table)
    if table and (abi not in FIA_ABIS or kv_layout not in PAGED_LAYOUTS
                  or any(type(block) is not int or block < 0 for row in table for block in row)):
        raise ModelingError("attention_fia_block_table_invalid")
    return table


@dataclass(frozen=True, slots=True, init=False)
class AttentionContract(_AttentionContractFields):
    """Rank-local Q/K/V and selection geometry before architecture selection.

    Each sequence is (query_count, total_kv_length). Causal queries are
    end-aligned in that length. An explicit sparse list contains physical
    byte addresses for one shared KV head, one list per query. For packed
    KV, L2 reuse requires explicit addresses on a named backing allocation
    at its declared producer version.
    """

    def __init__(
        self,
        query_tokens: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        selected_tokens: int | None = None,
        sequences: tuple[tuple[int, int], ...] = (),
        phase: str = "decode",
        causal: bool = False,
        window_size: int = 0,
        kv_layout: str = "BSH",
        quant_mode: int = QUANT_MODE_BF16,
        abi: str = FIA_ABI,
        block_size: int = FIA_TILE,
        splits: int = 1,
        return_lse: bool = False,
        batch_size: int = 1,
        shared_prefix: bool = False,
        precompute_scale_addr: bool = False,
        ssmax: bool = False,
        metadata_reuse: bool = False,
        panel_mode: str = "shipping",
        cp_plan: _ContextParallelPlan | tuple[_ContextParallelPlan, ...] | None = None,
        selection_lists: tuple[tuple[int, ...], ...] = (),
        fia_template: FiaPanelPlan | None = None,
        kv_tensor_id: str = "",
        kv_version: int = 0,
        query_block_size: int | None = None,
        dst_type_max: float = 0.0,
        block_table: tuple[tuple[int, ...], ...] | tuple[int, ...] = (),
        sequence_query_spans: tuple[tuple[tuple[int, int], ...], ...] = (),
    ) -> None:
        if any(type(value) is not int or value < 1 for value in (
            num_heads, num_kv_heads, head_dim, v_head_dim,
            block_size, splits, batch_size,
        )):
            raise ModelingError("attention_positive_integer_geometry_required")
        if (type(query_tokens) is not int or query_tokens < 0
                or (not query_tokens and not sequences)):
            raise ModelingError("attention_positive_integer_geometry_required")
        if num_heads % num_kv_heads != 0:
            raise ModelingError("attention_head_group_divisibility_required")
        if (phase not in {"prefill", "decode"} or kv_layout not in KV_LAYOUTS
                or window_size < 0 or panel_mode not in {"shipping", "tile_solver_candidate"}):
            raise ModelingError("attention_phase_layout_window_or_panel_mode_invalid")
        if abi == MINDIE_V3_ABI:
            modes = MINDIE_V3_MODES
        elif abi == SFA_V1_ABI:
            modes = SFA_V1_MODES
        elif abi == C8_CANN_OPERATOR_ABI:
            modes = C8_UPSTREAM_MODES
        else:
            modes = SUPPORTED_QUANT_MODES
        if abi not in SUPPORTED_ABIS or type(quant_mode) is not int or quant_mode not in modes:
            raise unmodeled("attention_abi_or_quant_mode", f"Bind attention ABI {abi} and quantization {quant_mode}")
        if (type(kv_version) is not int or kv_version < 0 or not isinstance(kv_tensor_id, str)
                or (query_block_size is not None
                    and (type(query_block_size) is not int or query_block_size < 1))
                or not isfinite(dst_type_max) or dst_type_max < 0):
            raise ModelingError("attention_invalid_storage_contract")
        raw_sequences = tuple(tuple(pair) for pair in sequences)
        table = _attention_table(block_table, abi, kv_layout)
        if any(len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair) for pair in raw_sequences):
            raise ModelingError("attention_sequence_geometry_invalid")
        sequences = tuple((pair[0], pair[1]) for pair in raw_sequences)
        if sequences and (any(causal and q > kv for q, kv in sequences) or sum(q for q, _ in sequences) != query_tokens):
            raise ModelingError("attention_sequence_geometry_invalid")
        if selected_tokens is not None and (type(selected_tokens) is not int or selected_tokens < 0):
            raise ModelingError("attention_selected_tokens_invalid")
        lists = tuple(tuple(rows) for rows in selection_lists)
        if lists and (num_kv_heads != 1 or len(lists) != query_tokens
                      or any(type(a) is not int or a < 0 for rows in lists for a in rows)):
            raise ModelingError("attention_selection_list_geometry_invalid")
        if not (sequences or lists or selected_tokens is not None):
            raise ModelingError("attention_selection_geometry_required")
        cp_plans = (cp_plan,) if isinstance(cp_plan, _ContextParallelPlan) else tuple(cp_plan or ())
        if any(p.phase != phase or (p.case == COMPLETE_KV_SPARSE_PREFILL and return_lse)
               for p in cp_plans):
            raise ModelingError("attention_cp_consumer_contract_mismatch")
        q_spans = tuple(
            tuple(tuple(int(bound) for bound in span) for span in req_spans)
            for req_spans in (sequence_query_spans or ())
        )
        if q_spans and (
            not sequences or len(q_spans) != len(sequences)
            or any(
                len(span) != 2 or span[0] < 0 or span[1] < span[0] or span[1] > kv
                for (_, kv), req_spans in zip(sequences, q_spans, strict=True)
                for span in req_spans
            )
            or any(
                req_spans and sum(hi - lo for lo, hi in req_spans) != q
                for (q, _), req_spans in zip(sequences, q_spans, strict=True)
            )
        ):
            raise ModelingError("attention_sequence_geometry_invalid")
        _AttentionContractFields.__init__(
            self,
            query_tokens=query_tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            selected_tokens=selected_tokens,
            sequences=sequences,
            phase=phase,
            causal=causal,
            window_size=window_size,
            kv_layout=kv_layout,
            quant_mode=quant_mode,
            abi=abi,
            block_size=block_size,
            splits=splits,
            return_lse=return_lse,
            batch_size=batch_size,
            shared_prefix=shared_prefix,
            precompute_scale_addr=precompute_scale_addr,
            ssmax=ssmax,
            metadata_reuse=metadata_reuse,
            panel_mode=panel_mode,
            cp_plan=cp_plans or None,
            selection_lists=lists,
            fia_template=fia_template,
            kv_tensor_id=kv_tensor_id,
            kv_version=kv_version,
            query_block_size=query_block_size,
            dst_type_max=dst_type_max,
            block_table=table,
            sequence_query_spans=tuple(tuple((span[0], span[1]) for span in row) for row in q_spans),
        )

    def _query_visible_count(self, pos: int, kv: int) -> int:
        if self.sequences and self.causal:
            visible = pos + 1
            return min(visible, self.window_size) if self.window_size else visible
        if self.sequences and self.window_size:
            radius = self.window_size - 1
            return max(0, min(kv, pos + self.window_size) - max(0, pos - radius))
        if self.window_size:
            band = self.window_size if self.causal else (2 * self.window_size - 1)
            return min(kv, band)
        return kv

    def _selection_sequences(self) -> tuple[tuple[int, int], ...]:
        if self.sequences:
            return self.sequences
        if self.selected_tokens is None:
            raise ModelingError("attention_selection_geometry_required")
        return ((self.query_tokens, self.selected_tokens),)

    def row_counts(self) -> Iterable[int]:
        """Yield the cardinality of each query's visible selection."""
        if self.selection_lists:
            yield from map(len, self.selection_lists)
            return
        for idx, (q, kv) in enumerate(self._selection_sequences()):
            selected = kv if self.selected_tokens is None else self.selected_tokens
            if self.sequences and idx < len(self.sequence_query_spans) and self.sequence_query_spans[idx]:
                spans = self.sequence_query_spans[idx]
            else:
                spans = ((kv - q, kv),) if self.sequences else ((0, q),)
            for lo, hi in spans:
                for pos in range(lo, hi):
                    yield min(self._query_visible_count(pos, kv), selected)

    def _span_row_stats(self, lo: int, hi: int, kv: int, selected: int) -> tuple[int, int]:
        """Exact ``(sum, max)`` of ``min(_query_visible_count(pos, kv), selected)`` over ``[lo, hi)``."""
        if hi <= lo:
            return 0, 0
        if self.sequences and self.causal:
            cap = min(selected, self.window_size) if self.window_size else selected
            mid = min(hi, max(lo, cap))
            n_ramp = mid - lo
            n_flat = hi - mid
            total = (n_ramp * (lo + mid + 1) // 2 if n_ramp > 0 else 0) + n_flat * cap
            return total, min(hi, cap)
        if self.sequences and self.window_size:
            w = self.window_size
            radius = w - 1
            height = min(kv, 2 * w - 1, selected)
            if height <= 0:
                return 0, 0
            plat_lo = height - w
            plat_hi = kv + radius - height + 1
            total = 0
            r_lo = max(lo, 1 - w)
            r_hi = min(hi, plat_lo)
            if r_hi > r_lo:
                total += (r_hi - r_lo) * (r_lo + r_hi - 1 + 2 * w) // 2
            p_lo = max(lo, plat_lo)
            p_hi = min(hi, plat_hi)
            if p_hi > p_lo:
                total += (p_hi - p_lo) * height
            f_lo = max(lo, plat_hi)
            f_hi = min(hi, kv + radius)
            if f_hi > f_lo:
                total += (f_hi - f_lo) * (2 * (kv + radius) - f_lo - f_hi + 1) // 2
            if p_hi > p_lo:
                span_max = height
            elif hi <= plat_lo:
                span_max = max(0, hi - 1 + w)
            else:
                span_max = max(0, kv + radius - lo)
            return total, span_max
        if self.window_size:
            band = self.window_size if self.causal else (2 * self.window_size - 1)
            val = min(kv, band, selected)
            return (hi - lo) * val, val
        val = min(kv, selected)
        return (hi - lo) * val, val

    def _row_count_summary(self) -> tuple[int, int]:
        """Return exact ``(sum(row_counts()), max(row_counts(), default=0))`` in O(spans)."""
        if self.selection_lists:
            total = 0
            maximum = 0
            for rows in self.selection_lists:
                count = len(rows)
                total += count
                if count > maximum:
                    maximum = count
            return total, maximum
        total = 0
        maximum = 0
        for idx, (q, kv) in enumerate(self._selection_sequences()):
            selected = kv if self.selected_tokens is None else self.selected_tokens
            if self.sequences and idx < len(self.sequence_query_spans) and self.sequence_query_spans[idx]:
                spans = self.sequence_query_spans[idx]
            else:
                spans = ((kv - q, kv),) if self.sequences else ((0, q),)
            for lo, hi in spans:
                if hi <= lo:
                    continue
                span_total, span_max = self._span_row_stats(lo, hi, kv, selected)
                total += span_total
                if span_max > maximum:
                    maximum = span_max
        return total, maximum

    def total_row_counts(self) -> int:
        """Exact sum of visible selection cardinalities across all queries."""
        if self.selection_lists:
            return sum(map(len, self.selection_lists))
        return self._row_count_summary()[0]

    def max_row_count(self) -> int:
        """Exact maximum visible selection cardinality across all queries (0 if empty)."""
        if self.selection_lists:
            return max(map(len, self.selection_lists), default=0)
        return self._row_count_summary()[1]

    @property
    def useful_flops(self) -> int:
        return 2 * self.num_heads * self.total_row_counts() * (self.head_dim + self.v_head_dim)


@dataclass(frozen=True, slots=True)
class FiaPanelPlan:
    """Physical BMM1 K panels, BMM2 output panels and independent slot depths."""

    k_panels: tuple[int, ...]
    v_panels: tuple[int, ...]
    q_l1_slots: int
    k_l1_slots: int
    v_l1_slots: int
    p_l1_slots: int
    l0a_slots: int
    l0b_slots: int
    l0c_slots: int
    tiling_key: str = ""
    c2_via_gm: bool = False
    ub_souter_rows: int = 0


DEFAULT_QUERY_TILE: int = 128
DEFAULT_RECURRENT_CHUNK: int = 64


@dataclass(frozen=True)
class AttentionPolicy:
    query_tile: int = DEFAULT_QUERY_TILE
    reuse_kv_across_query_heads: bool = True
    fused_batch: bool = True
    recurrent_chunk: int = DEFAULT_RECURRENT_CHUNK
    kv_storage: str = "auto"

    def __post_init__(self) -> None:
        if self.kv_storage not in {"auto", "paged"}:
            raise ModelingError("attention_kv_storage_requires_auto_or_paged")


# Caller citations used when projecting source evidence.
_CALLER_ATTENTION_ATTENTION_C8_MXFP_PY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/attention/attention_c8_mxfp.py",
    "c7e5f05eb6db1f3e319994791fe2efe62c3e0b30daae1ec0178cf94a59fa687c",
)
_CALLER_ATTENTION_ATTENTION_V1_PY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/attention/attention_v1.py",
    "1194f995eccb90309140d2e19e6dcc2291548cd58d8523c24a5ee1c79836360a",
)

_KV_RMS_REQUIRED_PLANES = 7  # projection, gamma, cos, sin, slots, RoPE and latent
_ROPE_OPS_PER_ELEMENT = 3
_QFA_ABI = cann_symbols.QuantFlashAttn


def _kv_rms_rope_cache_program(
    op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv,
) -> LeafExecutionProgram:
    abi = op.validate_executable_abi()
    if not hw.microarch.present or abi.aclnn_symbol != cann_symbols.KvRmsNormRopeCacheV2:
        raise ModelingError("kv_rms_rope_cache_requires_bound_device")
    arch = hw.microarch.value
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    if len(op.input_ports) < _KV_RMS_REQUIRED_PLANES or spec.tokens < 0:
        raise ModelingError("kv_rms_rope_cache_requires_projection_and_cache_planes")
    kv, gamma, cos, sin, slots, rope, latent, *coefficients = op.input_ports
    rows = spec.tokens
    norm_width, rope_width = latent.logical_shape[-1], rope.logical_shape[-1]
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    units = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    depth = _ceil_div(rows, len(units)) if rows else 1
    owners = units[:_ceil_div(rows, depth)]
    reads = tuple(
        DirectionalHbmAccess(die, "read", size, _align(size, sector), 0, _align(size, sector),
                             sector, _align(size, sector), "mte2_aiv", operand_port=Slot.of(PortName(port.port_name)))
        for port in (kv, gamma, cos, sin, slots, *coefficients)
        if rows and not port.onchip_ub_resident and (size := port.payload_bytes)
    )
    # Static QuantFlashMLA coefficients are *inputs*. A block-scale
    # output is only owned here when the cache contract declares one.
    mx = spec.cache_dtype is DTypeCode.MXFP8 or spec.scale_plane == ScaleFormat.E8M0_BLOCK1X32.value
    if mx and hw.soc_arch != DeviceArch.A5.value:
        raise ModelingError("kv_rms_rope_mx_requires_arch35")
    scale_width = spec.scale_bytes_per_token
    if mx:
        expected = _ceil_div(norm_width, _QFA_SCALE_GROUP) + _ceil_div(rope_width, _QFA_SCALE_GROUP)
        if scale_width not in {0, expected}:
            raise ModelingError("kv_rms_rope_mx_scale_extent_mismatch")
        scale_width = expected
    elem = 1 if mx else dtype_bytes(spec.cache_dtype)
    planes = (
        (ceil(norm_width * elem), _operand_port(op.output_ports, latent.port_name, "kv_cache", "latent_cache")),
        (ceil(rope_width * elem), _operand_port(op.output_ports, rope.port_name, "kr_cache", "rope_cache")),
        (scale_width, _operand_port(op.output_ports, "scale_cache", "kv_scale")),
    )
    writes = tuple(
        DirectionalHbmAccess(die, "write", size, _align(size, sector), 0, _align(size, sector),
                             sector, _align(size, arch.hbm_burst_granule_bytes), "mte3", operand_port=port_name)
        for width, port_name in planes if (size := rows * width)
    )
    additions, reductions, reciprocal_roots = rms_work(rows, norm_width)
    rotation = _ROPE_OPS_PER_ELEMENT * rows * rope_width
    operations = additions + reductions + reciprocal_roots + rotation
    conversion = spec.conversion_work()
    if mx:
        conversion = _MX_QUANT_OPS_PER_VALUE * rows * (norm_width + rope_width)
    elif not conversion and spec.cache_dtype in _FIA_FP8_CACHE:
        # Multiply by the static reciprocal and narrow both normalized planes.
        conversion = 2 * rows * (norm_width + rope_width)
    read_bytes = sum(access.aligned_bytes for access in reads)
    write_bytes = sum(int(access.dram_service_bytes) for access in writes)
    store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    store_caps = (PipeCapTerm("mte3", store.value * rows / (depth * _MS_PER_S)),) if rows and store.found else ()
    vector = (PipePlacement("aiv", owners),) if owners else ()
    stages = [
        LeafStageSpec("load_projection_and_coefficients", ResourceWorkTerms(hbm_read_bytes=read_bytes),
                      hbm_accesses=reads, placement=(PipePlacement("mte2_aiv", owners),) if owners else ()),
        LeafStageSpec("normalize_and_rotate", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", operations),)), placement=vector),
    ]
    if conversion:
        stages.append(LeafStageSpec("quantize_cache", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", conversion),)),
                                    placement=vector))
    stages.append(LeafStageSpec("write_slots", ResourceWorkTerms(hbm_write_bytes=write_bytes), hbm_accesses=writes,
                                placement=(PipePlacement("mte3", owners),) if owners else (), caps=store_caps))
    total = _total(stages, "bf16")
    compute_us = total.vector_time_us(dict(hw.vector_peaks_tflops))
    hbm_us = hbm_service_time(
        read_bytes / (arch.hbm_read_gbps * 1000), write_bytes / (arch.hbm_write_gbps * 1000), arch.hbm_rw_alpha,
    )
    capture = op.capture_eligibility.value_or(CaptureEligibility(
        op.capture_mode != "eager", op.capture_mode,
        "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
    ))
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "AIV", capture, TheoreticalLowerBound(compute_us, hbm_us, 0, l_star_us=max(compute_us, hbm_us)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
        op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")),
        emitted_ports=op.output_ports, stages=tuple(stages),
        sync_edges=tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(stages)),
        memory_delta=MemoryFootprintDelta(
            hbm_read_bytes=read_bytes, hbm_write_bytes=write_bytes,
            l2_miss_bytes=read_bytes + sum(a.miss_bytes for a in writes),
        ),
    )


def _gbsa_cold_rows(
    spec: AttentionKernelSpec, paged: PagedAttentionParams, widths: tuple[int, ...], limit: int,
) -> int:
    """Explicit lists contain physical addresses. A named identity narrows the address space."""
    if paged.selection_lists:
        if not paged.selection_identities:
            return len({addr for row in paged.selection_lists for addr in row[:limit] if addr >= 0})
        keys: set[tuple[str, int, int, int]] = set()
        for i, (row, identity) in enumerate(zip(paged.selection_lists, paged.selection_identities, strict=True)):
            pool, seq, block = identity
            owner = i if not pool else -1 if block >= 0 else seq
            keys.update((pool, owner, block, addr) for addr in row[:limit] if addr >= 0)
        return len(keys)
    if paged.selection_is_estimated or not spec.sequences:
        return sum(widths)
    # Count-only speculative decode can share the selected union within
    # a query tile. Cross-request reuse requires explicit addresses.
    cold = pos = 0
    for q, _ in spec.sequences:
        cold += sum(max(widths[i:min(i + _FIA_TILE, pos + q)]) for i in range(pos, pos + q, _FIA_TILE))
        pos += q
    return cold


@dataclass(frozen=True, slots=True)
class _GbsaTraffic:
    reads: tuple[DirectionalHbmAccess, ...]
    writes: tuple[DirectionalHbmAccess, ...]


def _gbsa_transfers(
    op: PhysicalKernelOp, spec: AttentionKernelSpec, hw: ResolvedHardwareEnv, paged: PagedAttentionParams,
    widths: tuple[int, ...], limit: int, copies: int,
) -> _GbsaTraffic:
    """Charge K and V once per reader, but only cold sectors to HBM."""
    arch = hw.microarch.value
    sector, burst, die = arch.l2_sector_bytes, arch.hbm_burst_granule_bytes, op.occurrence_key[2]
    reads: list[DirectionalHbmAccess] = []
    writes: list[DirectionalHbmAccess] = []
    resident = {p.port_name for p in (*op.input_ports, *op.output_ports) if p.onchip_ub_resident}

    def move(
        size: int, port: Slot[PortName], *, write: bool = False, hits: int = 0, meta: bool = False,
    ) -> None:
        if not size or (port.present and port.value.value in resident):
            return
        cold = _align(size - hits, sector)
        replay = _align(hits, sector)
        pipe: PipeName = "mte3" if write else "mte2_aiv" if meta else "mte2_aic"
        transfer = DirectionalHbmAccess(
            die, "write" if write else "read", size, cold + replay, replay, cold, sector, _align(cold, burst), pipe,
            operand_port=port,
        )
        (writes if write else reads).append(transfer)

    rows = spec.query_tokens * spec.num_q_heads
    move(ceil(rows * spec.v_head_dim * dtype_bytes(spec.output_dtype)), _operand_port(op.output_ports, "output", "out"),
         write=True)
    if spec.return_lse:
        move(rows * _FP32_BYTES, _operand_port(op.output_ports, "softmax_lse", "lse"), write=True)
    pairs = sum(widths)
    cold = _gbsa_cold_rows(spec, paged, widths, limit) * spec.num_kv_heads
    queries = sum(w > 0 for w in widths) * spec.num_q_heads
    q = ceil(queries * spec.head_dim * dtype_bytes(spec.query_dtype))
    move(q, _operand_port(op.input_ports, "query", "q"))
    k = ceil(spec.head_dim * dtype_bytes(spec.kv_dtype))
    v = ceil(spec.v_head_dim * dtype_bytes(spec.kv_dtype))
    count = pairs * spec.num_kv_heads * copies
    fits = (q + cold * (k + v) <= arch.l2_bytes * arch.l2_effective_fraction
            and any(pipe == TransferPipe.L2.value for pipe, _ in arch.pipe_rates_per_s))
    replay = count - cold if fits else 0
    move(count * k, _operand_port(op.input_ports, "key", "k", "key_cache"), hits=replay * k)
    move(count * v, _operand_port(op.input_ports, "value", "v", "value_cache"), hits=replay * v)

    # QSA's [T, K+3] includes residual slots. They are not block IDs.
    # Page tables and per-row counts are separate operands, never TopK lists.
    tables = ("block_table", "page_table", "kv_block_table")
    index_ports = []
    for port in op.input_ports:
        if port.port_name in tables or port.dtype not in {DTypeCode.INT32, DTypeCode.INT64}:
            continue
        if port.port_name in {OperandName.SPARSE_BLOCK_COUNT.value, OperandName.SEQUSED_KV.value, OperandName.CU_SEQLENS_Q.value, OperandName.METADATA.value, OperandName.TOPK_LENGTH.value}:
            move(port.payload_bytes, Slot.of(PortName(port.port_name)), meta=True)
        elif len(port.logical_shape) >= _GBSA_SELECTION_MIN_RANK:
            index_ports.append(port)
    index_amount = op.logical_attrs.selection_index_read_bytes
    if index_amount.present or not index_ports:
        entries = sum(min(len(row), limit) for row in paged.selection_lists)
        size = ceil(index_amount.value) if index_amount.present else entries * _INDEX_BYTES
        move(size, _operand_port(op.input_ports, *(p.port_name for p in index_ports)), meta=True)
    else:
        for port in index_ports:
            shape = port.logical_shape
            residual = (len(shape) == _GBSA_SELECTION_MIN_RANK and shape[-1] > _GBSA_QSA_RESIDUAL_SLOTS
                        and shape[-1] % _GBSA_QSA_POOL_RATIO == _GBSA_QSA_RESIDUAL_SLOTS
                        and port.port_name in {PhysicalPort.OUTPUT.value, OperandName.COMPACT_INDICES.value, OperandName.QSA_INDICES.value})
            size = (shape[0] * (shape[-1] - _GBSA_QSA_RESIDUAL_SLOTS) * ceil(dtype_bytes(port.dtype))
                    if residual else port.physical_bytes)
            move(size, Slot.of(PortName(port.port_name)), meta=True)
    table = _operand_port(op.input_ports, *tables)
    if table.present or paged.block_table or (spec.paged.present and spec.kv_layout in _PAGED):
        if paged.page_touches:
            if len(paged.page_touches) != len(widths) or any(count < 0 for count in paged.page_touches):
                raise ModelingError("gbsa_invalid_page_touches")
            touches = sum(min(count, width) for count, width in zip(paged.page_touches, widths, strict=True))
        elif paged.selection_lists:
            # PA_BBND has one page ID per physical block, independent of which
            # KV head uses it. A row of scattered addresses can span many pages.
            page_bytes = paged.page_size * spec.num_kv_heads * k
            touches = sum(len({a // page_bytes for a in row[:limit] if a >= 0}) for row in paged.selection_lists)
        else:
            touches = sum(_ceil_div(w, paged.page_size) for w in widths)
        move(touches * _INDEX_BYTES, table, meta=True)
    return _GbsaTraffic(tuple(reads), tuple(writes))


def _gbsa_stage_caps(
    spec: AttentionKernelSpec,
    hw: ResolvedHardwareEnv,
    *,
    block_dim: int,
    active_aivs: tuple[int, ...],
    tiles: SparseTiles,
) -> tuple[float, tuple[PipeCapTerm, ...], float, float, float, float, tuple[PipeCapTerm, ...]]:
    """Derive GBSA cold gather HBM rate, fixpipe bounds, and softmax AIV cap."""
    arch = hw.microarch.value
    kv_elem = dtype_bytes(spec.kv_dtype)
    gather_row_bytes = ceil(min(spec.head_dim, spec.v_head_dim) * kv_elem)
    full_hbm_r = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
    gather_bw = hw.gather_cold_bw(gather_row_bytes)
    hbm_r_rate = min(full_hbm_r, gather_bw.value) if gather_bw.found else full_hbm_r
    cold_aic = hw.cold_aic_hbm_bw(block_dim)
    if cold_aic.found:
        hbm_r_rate = min(hbm_r_rate, cold_aic.value)
    else:
        hbm_r_rate = min(hbm_r_rate, arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(block_dim)))
    mte2 = matrix_copy_rate(hw, arch, block_dim) * tiles.schedule.kv_lanes / block_dim
    load_caps = (PipeCapTerm("hbm_r", hbm_r_rate / _MS_PER_S), PipeCapTerm("mte2_aic", mte2 / _MS_PER_S))
    load_setup_ms = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / _NS_PER_MS
    fixpipe_setup_ms = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0)) / _NS_PER_MS
    fixpipe_in = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic").value_or(0.0)
    fixpipe_out = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value_or(0.0)
    fixpipe_nominal = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(block_dim))
    fixpipe_out_bps = min(fixpipe_nominal, fixpipe_out * block_dim) if fixpipe_out else fixpipe_nominal
    fixpipe_in_bps = fixpipe_in * block_dim if fixpipe_in else 2 * fixpipe_out_bps
    alu_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0)
    sfu_rate = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0.0)
    if alu_rate > 0 and sfu_rate > 0:
        softmax_per_aiv = tiles.softmax_ops / (
            (tiles.softmax_ops - tiles.exponentials) / alu_rate + tiles.exponentials / sfu_rate
        )
    else:
        softmax_per_aiv = alu_rate or sfu_rate
    lanes = min(len(active_aivs), tiles.schedule.score_lanes)
    softmax_caps = (PipeCapTerm("aiv", softmax_per_aiv * lanes / _MS_PER_S),) if softmax_per_aiv else ()
    return hbm_r_rate, load_caps, load_setup_ms, fixpipe_setup_ms, fixpipe_in_bps, fixpipe_out_bps, softmax_caps


def _gbsa_build_stages(
    spec: AttentionKernelSpec, hw: ResolvedHardwareEnv, *, precision: ComputePrecision, die: int,
    qk: int, pv: int, tiles: SparseTiles, traffic: _GbsaTraffic,
    active_aics: tuple[int, ...], active_aivs: tuple[int, ...], paired_mix: bool,
) -> tuple[list[LeafStageSpec], int]:
    """Route each QK, probability and PV panel through its physical handoff."""
    arch, plan = hw.microarch.value, tiles.schedule
    sector, block_dim = arch.l2_sector_bytes, len(active_aics)
    read = sum(a.dram_service_bytes for a in traffic.reads)
    write = sum(a.dram_service_bytes for a in traffic.writes)
    vector = (PipePlacement("aiv", active_aivs),)
    cube = tuple(PipePlacement(pipe, active_aics) for pipe in _GBSA_CUBE_PIPES)
    loads = (PipePlacement("mte2_aic", active_aics), PipePlacement("mte2_aiv", active_aivs))
    load_placement = tuple(p for p in loads if any(a.copy_pipe == p.pipe for a in traffic.reads))
    store = LeafStageSpec("store_output", ResourceWorkTerms(hbm_write_bytes=write),
                          placement=(PipePlacement("mte3", active_aivs),) if write else (), hbm_accesses=traffic.writes)
    if not tiles.issued_cells:
        return [LeafStageSpec("load_sparse_operands", ResourceWorkTerms(hbm_read_bytes=read),
                              placement=load_placement, hbm_accesses=traffic.reads), store], 0
    hbm_rate, load_caps, load_ms, fix_ms, fix_in, fix_out, softmax_caps = _gbsa_stage_caps(
        spec, hw, block_dim=block_dim, active_aivs=active_aivs, tiles=tiles,
    )
    q_elem, kv_elem = dtype_bytes(spec.query_dtype), dtype_bytes(spec.kv_dtype)
    dk, dv = _align(spec.head_dim, _CUBE_FRACTAL), _align(spec.v_head_dim, _CUBE_FRACTAL)
    score_bytes = tiles.fixpipe_cells * _FP32_BYTES
    prob_bytes = ceil(tiles.fixpipe_cells * q_elem)
    pv_bytes = tiles.value_rows * dv * _FP32_BYTES
    via_gm = not paired_mix
    pv_via_gm = via_gm or spec.v_head_dim > _FIA_GQA_WIDTH
    prob_via_gm = not arch.has_ub_to_l1
    workspace = (
        block_dim * _GBSA_WORKSPACE_BLOCK_ELEMS
        * (_GBSA_WORKSPACE_FP32_SLOTS * _FP32_BYTES + ceil(q_elem)) * _GBSA_TRIPLE_BUFFERS
    ) if (via_gm or pv_via_gm or prob_via_gm) else 0
    fits = (workspace + read <= arch.l2_bytes * arch.l2_effective_fraction
            and any(pipe == TransferPipe.L2.value for pipe, _ in arch.pipe_rates_per_s))
    intra_block = (hw.soc_arch == DeviceArch.A5.value and paired_mix and hw.dispatch_envelope.present
                   and hw.dispatch_envelope.value.mode4_supported)
    sync_band = "mode4_intra_block_ns" if intra_block else "mode2_paired_ns"
    paired_ms = hw.primitive_band("P13_crosscore_sync", sync_band).value_or(0.0) / _NS_PER_MS
    barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / _NS_PER_MS
    sync_ms = plan.depth * paired_ms * (_GBSA_GM_HANDOFF_SYNC_WEIGHT if via_gm else 1.0)
    stages = [LeafStageSpec(
        "load_sparse_operands", ResourceWorkTerms(hbm_read_bytes=read), latency_ms=plan.depth * load_ms,
        placement=load_placement, hbm_accesses=traffic.reads, caps=load_caps,
    )]

    def spill(size: int, pipe: PipeName) -> tuple[DirectionalHbmAccess, ...]:
        aligned = _align(size, sector)
        hit = aligned if fits else 0
        direction: Literal["read", "write"] = "write" if pipe in {TransferPipe.FIXPIPE.value, TransferPipe.MTE3.value} else "read"
        return (DirectionalHbmAccess(die, direction, size, aligned, hit, aligned - hit, sector, aligned - hit, pipe),)

    def reload(name: str, size: int, *, to_cube: bool = False) -> None:
        pipe: PipeName = "mte2_aic" if to_cube else "mte2_aiv"
        transfers = spill(size, pipe)
        stages.append(LeafStageSpec(
            name, ResourceWorkTerms(hbm_read_bytes=transfers[0].miss_bytes), hbm_accesses=transfers,
            placement=(PipePlacement(pipe, active_aics if to_cube else active_aivs),),
            caps=() if fits else (PipeCapTerm("hbm_r", hbm_rate / _MS_PER_S),),
        ))

    def multiply(name: str, flops: int, a: int, b: int, size: int, gm: bool, lanes: float) -> None:
        transfers = spill(size, "fixpipe") if gm else ()
        delivered = transfers[0].aligned_bytes if gm else size
        fix = fixpipe_transfer_rate(size, delivered, fix_in, fix_out)
        cap = matrix_load_cap(hw, arch, block_dim, a_bytes=a, b_bytes=b, transpose_b=name == AttentionStage.QK.value)
        stages.append(LeafStageSpec(
            name, ResourceWorkTerms(
                aic_flops=((precision, flops),), mte1_bytes=a + b, fixpipe_bytes=0 if gm else size,
                hbm_write_bytes=sum(t.miss_bytes for t in transfers),
            ), latency_ms=plan.depth * fix_ms + sync_ms, placement=cube, hbm_accesses=transfers,
            caps=(PipeCapTerm("aic", lanes / arch.aic_count), replace(cap, max_rate=cap.max_rate * lanes / block_dim),
                  PipeCapTerm("fixpipe", fix * lanes / block_dim / _MS_PER_S)),
        ))

    multiply("qk", qk, ceil(tiles.query_rows * dk * q_elem), ceil(plan.key_rows * dk * kv_elem),
             score_bytes, via_gm, plan.qk_lanes)
    if via_gm:
        reload("gbsa_score_workspace_read", score_bytes)
    probs = spill(prob_bytes, "mte3") if prob_via_gm else ()
    stages.append(LeafStageSpec(
        "online_softmax", ResourceWorkTerms(
            aiv_ops_by_dtype=(("fp32", tiles.softmax_ops),), mte3_bytes=0 if probs else prob_bytes,
            hbm_write_bytes=sum(t.miss_bytes for t in probs),
        ), latency_ms=sync_ms, placement=(*vector, PipePlacement("mte3", active_aivs)),
        hbm_accesses=probs, caps=softmax_caps,
    ))
    if probs:
        reload("gbsa_prob_workspace_read", prob_bytes, to_cube=True)
    multiply("pv", pv, ceil(tiles.issued_cells * q_elem), ceil(plan.value_rows * dv * kv_elem),
             pv_bytes, pv_via_gm, plan.pv_lanes)
    if pv_via_gm:
        reload("gbsa_pv_workspace_read", pv_bytes)
    alu = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0)
    rate = alu * min(len(active_aivs), plan.update_lanes) / _MS_PER_S
    # LSE is the running maximum plus log of the running denominator.
    lse_ops = 2 * spec.query_tokens * spec.num_q_heads if spec.return_lse else 0
    stages.append(LeafStageSpec(
        "update_output", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", tiles.output_ops + lse_ops),)),
        placement=vector, caps=(PipeCapTerm("aiv", rate),) if rate else (),
    ))
    stages.append(replace(store, latency_ms=barrier_ms if via_gm else 0.0))
    return stages, workspace


def _gbsa_program(op: PhysicalKernelOp, spec: AttentionKernelSpec, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
    """Schedule the selected QK and PV work with active-core placement, gather caps, and GM handoffs."""
    abi = op.abi_binding
    if abi.aclnn_symbol != cann_symbols.BlockSparseAttention or abi.abi_id != GBSA_ABI:
        raise ModelingError(f"gbsa_abi_binding_mismatch:{op.occurrence_key}")
    if not hw.microarch.present:
        raise ModelingError("attention_microarchitecture_required")
    arch = hw.microarch.value
    precision = _fia_precision(spec.query_dtype)
    local_pairs = op.logical_attrs.attention_local_pairs
    paged = spec.paged
    pairs = local_pairs.value if local_pairs.present else (
        spec.visible_pairs() if paged.present and (paged.value.selected_tokens.present or paged.value.selection_lists)
        else None
    )
    if pairs is None:
        raise ModelingError(f"gbsa_selected_pairs_required:{op.occurrence_key}")
    params = paged.value_or(PagedAttentionParams(page_size=_FIA_TILE))
    page_size = params.page_size
    if min(page_size, spec.num_kv_heads, spec.num_q_heads) <= 0 or spec.num_q_heads % spec.num_kv_heads:
        raise ModelingError("gbsa_invalid_group_or_page_geometry")
    # The local pair budget is authoritative for count-only contracts.
    # Explicit lists can include sentinels and stale slots after top-k.
    max_slots = max(map(len, params.selection_lists), default=0)
    limit = min(params.selected_tokens.value_or(max_slots), spec.window_size or max_slots)
    widths = selected_widths(spec.query_tokens, spec.sequences, pairs, spec.causal, params.selection_lists, limit)
    pairs = sum(widths)
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    exact_q1_head_split = (
        spec.batch_size == 1 and spec.query_tokens == 1 and spec.num_q_heads == _GBSA_Q1_SPLIT_HEADS
        and spec.num_kv_heads == 1 and spec.head_dim == _FIA_GQA_WIDTH and page_size == _FIA_TILE
        and 0 < pairs <= _GBSA_Q1_SPLIT_TOPK * page_size and len(aics) >= _GBSA_Q1_HEAD_SPLIT_FACTOR
    )
    copies = _GBSA_Q1_HEAD_SPLIT_FACTOR if exact_q1_head_split else 1
    tiles = sparse_tiles(
        widths, heads=spec.num_q_heads, head_tile=spec.num_q_heads // (spec.num_kv_heads * copies),
        s2=params.s2_base_size or page_size, owners=len(aics), value_dim=spec.v_head_dim,
    )
    traffic = _gbsa_transfers(op, spec, hw, params, widths, limit, copies)
    block_dim = max(1, tiles.schedule.active)
    active_aics = aics[:block_dim]
    aiv_ratio = max(1, arch.aiv_count // arch.aic_count)
    paired_aivs = tuple(aiv for aiv in aivs if aiv // aiv_ratio in active_aics)
    paired_mix = len(paired_aivs) == len(active_aics) * aiv_ratio and arch.has_l0c_to_ub
    active_aivs = paired_aivs if paired_mix else aivs[:min(len(aivs), block_dim * aiv_ratio)]
    qk = 2 * tiles.issued_cells * _align(spec.head_dim, _CUBE_FRACTAL)
    pv = 2 * tiles.issued_cells * _align(spec.v_head_dim, _CUBE_FRACTAL)
    useful = sum(attention_matrix_work(pairs, spec.num_q_heads, spec.head_dim, spec.v_head_dim))
    stages, gbsa_workspace_bytes = _gbsa_build_stages(
        spec, hw, precision=precision, die=op.occurrence_key[2], qk=qk, pv=pv, tiles=tiles, traffic=traffic,
        active_aics=active_aics, active_aivs=active_aivs, paired_mix=paired_mix,
    )
    total = _total(stages, precision)
    copied = tuple(access for stage in stages for access in stage.hbm_accesses)
    hits = sum(access.hit_bytes for access in copied)
    misses = sum(access.miss_bytes for access in copied)
    compute_us = max((qk + pv) / (hw.native_cube_peak_tflops(precision) * 1e6),
                     total.vector_time_us(dict(hw.vector_peaks_tflops)))
    hbm_us = hbm_service_time(
        total.hbm_read_bytes / (arch.hbm_read_gbps * 1000),
        total.hbm_write_bytes / (arch.hbm_write_gbps * 1000),
        arch.hbm_rw_alpha,
    )
    bound = TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us))
    capture = op.capture_eligibility.value_or(CaptureEligibility(
        op.capture_mode != "eager", op.capture_mode,
        "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
    ))
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
        stream,
        emitted_ports=op.output_ports, stages=tuple(stages),
        sync_edges=tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(stages)),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, gbsa_workspace_bytes),
            l2_hit_bytes=hits, l2_miss_bytes=misses,
            hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
        ),
        useful_flops=Metric.present(((precision, useful),)),
    )


class _AttentionPhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """[Cohesive-Pipeline] Account for the operands and stage their ordered attention handoffs."""
        if op.spec.kind == "cache_commit":
            return _kv_rms_rope_cache_program(op, op.spec, hw)
        if isinstance(op.spec, (AttentionKernelSpec, VectorNormKernelSpec)) and op.spec.triton_program.present:
            return evaluate_triton_program(op.spec.triton_program.value, hw, op=op)
        if op.abi_binding.implementation_id in _ATTENTION_TRITON_IDS:
            return evaluate_triton_program(triton_program_for_op(op), hw, op=op)
        if op.spec.kind != "attention":
            raise ValueError("attention_kernel_spec_required")
        spec = op.spec
        if spec.mla.present or spec.sharedkv.present or spec.prolog.present:
            raise ValueError(f"attention_variant_requires_own_leaf:{spec.variant}")
        if min(spec.num_q_heads, spec.num_kv_heads, spec.head_dim, spec.v_head_dim) < 1:
            raise ValueError("attention_head_geometry_must_be_positive")
        if spec.num_q_heads % spec.num_kv_heads:
            raise ValueError("attention_query_heads_not_divisible_by_kv_heads")
        abi = op.validate_executable_abi()
        implementation = abi.implementation_id
        if implementation not in ATTENTION_LEAF_DESCRIPTOR.owned_implementation_ids:
            raise ValueError(f"attention_implementation_unregistered:{implementation}")
        if implementation == GBSA_GQA_IMPLEMENTATION:
            return _gbsa_program(op, spec, hw)
        qfa = spec.fa_quant_mode == QuantizedAttention.MXFP8_QFA.value
        expected_symbols = {_QFA_ABI} if qfa else FIA_ABIS
        if abi.aclnn_symbol not in expected_symbols or qfa != (implementation in _QFA_IMPLEMENTATIONS):
            raise ValueError(f"attention_abi_does_not_match_quant_mode:{implementation}:{spec.fa_quant_mode}")
        return self.fia_program(op, hw, spec)

    def fia_program(
        self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: AttentionKernelSpec,
    ) -> LeafExecutionProgram:
        """Shared FIA/QFA execution after ABI and shape resolution."""
        return _fia_program(op, hw, spec)


def paged_mla_qfa_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: AttentionKernelSpec,
) -> LeafExecutionProgram:
    """QuantFlashAttn has separate K and V, unlike a shared latent FIA cache."""
    mla = spec.mla.value
    width, value = spec.arithmetic_widths()
    if (not spec.paged.present or op.abi_binding.aclnn_symbol != _QFA_ABI
            or min(spec.num_kv_heads, width, value, mla.kv_lora_rank) <= 0
            or spec.num_q_heads < 1 or spec.num_q_heads % spec.num_kv_heads):
        raise ModelingError("paged_mla_qfa_geometry_invalid")
    projected = replace(spec, head_dim=width, v_head_dim=value, fa_quant_mode="mxfp8_qfa")
    return _AttentionPhysics().fia_program(op, hw, projected)


ATTENTION_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "attention", frozenset({"attention", "cache_commit", "vector_norm"}),
    frozenset({"fused_infer_attention_score", _GATHER_IMPLEMENTATION, GBSA_GQA_IMPLEMENTATION,
               cann_symbols.KvRmsNormRopeCacheV2, *_QFA_IMPLEMENTATIONS}) | _ATTENTION_TRITON_IDS,
    _AttentionPhysics(),
    declared_feature_flags=TRITON_BUFFER_FEATURE_FLAGS,
    supports_periodic_waves=True,
    upstream_sources=(_CALLER_ATTENTION_ATTENTION_V1_PY.relative_path, _CALLER_ATTENTION_ATTENTION_C8_MXFP_PY.relative_path),
)
