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

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import groupby, pairwise
from math import ceil, gcd, isfinite, lcm, log2, prod
from typing import Protocol, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.cann_attention_mla import (
    TEMPLATES as CANN_ATTENTION_TEMPLATES,
)
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTarget,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    VectorNormKernelSpec,
    attention_matrix_work,
    rms_work,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.triton import (
    ATTENTION_TRITON_KERNELS,
    TRITON_BUFFER_FEATURE_FLAGS,
    evaluate_triton_program,
    triton_program_for_op,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from ..matrix.dense_leaf import fixpipe_transfer_rate
from .tiling import (
    ARCH22_FAI_FD_N_SPLIT_HELPER,
    ARCH22_FAI_FD_Q_TILE,
    ARCH22_SPARSE_MODE_ALL_MASK,
    ARCH22_SPARSE_MODE_BAND,
    Arch22FaiFdPlan,
    resolve_arch22_fia_gqa_tiling,
    resolve_arch35_fia_gqa_tiling,
)


def gqa_l0c_to_ub_legal(
    *, tile_m: int, tile_n: int, output_bits: int, available_ub_bytes: int,
    split_k: int, paired_mix: bool, inline_gm_post_ops: int,
) -> bool:
    """Check NZ2DN alignment, UB capacity, and the MIX publication contract."""
    return (
        tile_m > 0 and tile_n > 0 and output_bits > 0
        and tile_m % 2 == 0 and (tile_m * output_bits) % (32 * 8) == 0
        and tile_n % 32 == 0
        and 0 < tile_m * tile_n * output_bits <= available_ub_bytes * 8
        and split_k == 1
        and paired_mix
        and inline_gm_post_ops == 0
    )


FIA_ABI = cann_symbols.FusedInferAttentionScore
_ATTENTION_TRITON_IDS = frozenset(kernel.value for kernel in ATTENTION_TRITON_KERNELS)
FIA_V3_ABI = next(template.abi_id for template in CANN_ATTENTION_TEMPLATES
                  if "FusedInferAttentionScoreV3" in template.aliases)
FIA_ABIS = frozenset({FIA_ABI, FIA_V3_ABI})
GBSA_ABI = cann_symbols.GenericBlockSparseAttention
_GBSA_SOFTMAX_OPS_PER_SCORE = 5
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
_PA_BSND_SEQUENCE_AXIS = -3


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
_FIA_PRECISIONS: dict[str, ComputePrecision] = {
    "bf16": "bf16", "fp16": "fp16", "fp32": "fp32", "hf32": "hf32", "int8": "int8", "int4": "int4",
    "fp8_e4m3": "fp8_e4m3", "fp8_e5m2": "fp8_e5m2", "hifloat8": "hifloat8", "fp4_e2m1": "fp4_e2m1",
    "mxfp8": "mxfp8", "mxfp4": "mxfp4", "bfloat16": "bf16", "float16": "fp16", "w8a8": "int8",
    "fp8": "fp8_e4m3",
}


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

_FIA_TILE = 128
_QFA_SCALE_GROUP = 32
_QFA_KERNEL_PAGE = 512
_ROPE_OPS_PER_ELEMENT = 3
_QFA_GROUP_QUERY_LIMIT = 80
_PAGED = frozenset({"PA_BSND", "PA_BBND", "PA_BNBD", "PA_NZ", "C8_MXFP"})
_QFA_ABI = cann_symbols.QuantFlashAttn
_QFA_IMPLEMENTATIONS = {"N2TGD": "qfa_mxfp8_n2tgd", "TND": "qfa_mxfp8_tnd"}
_GATHER_IMPLEMENTATION = "gqa_int8_nz_gather_bf16_fia"
_CUBE_FRACTAL = 16
_CUBE_OPERAND_ROW_BYTES = 32
_INDEX_BYTES = 4
_FP32_BYTES = 4
_FP32_BITS = 32
_SCORE_UB_ALIGN = 32
_S2_PIPELINE_SLOTS = 2
_FIA_PREFILL_PRELOAD_SLOTS = 3
_ARCH22_FIA_PREFILL_GROUP_ROWS = 512
_FIA_DECODE_QUERY_LIMIT = 16
_FIA_SEQUENCE_DESCRIPTOR_READS = 6  # Lengths, itinerary bounds, block table and workspace.
_FIA_CV_TRANSITIONS = 3  # QK -> softmax -> PV -> output update.
_FIA_COLD_DESCRIPTOR_CYCLES = 512
_FIA_PAGE_INDEX_CYCLES = 32
_S2_SHORT_PREFILL_Q_MAX = 8
_ONLINE_STATE_SCALARS = 2
_SPLIT_MERGE_SCALAR_OPS = 5
_FIA_FP8_CACHE = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2"})
_FIA_MXFP8_CACHE = frozenset({"mxfp8", "mxfp8_e4m3"})
_MX_KV_SCALE_BURST_BYTES = 512
_ARCH35_FP8_ANTIQUANT_OPS = 3  # 2x FP8->FP32 + 2x FP32->BF16/FP16 + Or + Mul (6 cyc / 128 elems)
_ARCH35_E8M0_EXPAND_OPS = 3    # Shift + 2x(Cmp+Sel) + Interleave (6 cyc / 128 E8M0 scales)
_ARCH35_ANTIQUANT_FD_BN_RATIO = 0.4
_ARCH35_ANTIQUANT_FD_GQA_MIN_KV = 2048
_ARCH35_ANTIQUANT_FD_MIN_SPLIT = 256
_FIA_GQA_WIDTH = 128
_ANTIQUANT_GQA_M_TILE = 16
_ANTIQUANT_GQA_S2_TILE = 512
_ARCH22_INT8_ANTIQUANT_CASTS = 3  # INT8 -> FP16 -> FP32 -> the cube operand.
_ARCH22_GM_MM2_BUFFERS = 2  # mm2 + v2 update workspaces in FiaTilingNonQuant.
_ARCH22_FAI_WS_BLOCK_ELEMS = 128 * 512  # WORKSPACE_BLOCK_SIZE_DB in FAInferTiling.
_ARCH22_FAI_WS_FP32_SLOTS = 3  # mm1, mm2 and update FP32 workspace buffers in FAInferTiling.
_ARCH22_SPARSE_MODE_CAUSAL = 3
_FIA_QUERY_LAYOUTS = frozenset({"BNSD", "BSND", "BSH", "TND"})
_NS_PER_MS = 1_000_000.0
_MS_PER_SECOND = 1_000


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _align(value: int, quantum: int) -> int:
    return _ceil_div(value, quantum) * quantum


def qfa_query_scale(tokens: int, heads: int, kv_heads: int, width: int,
                    max_query: int) -> tuple[StorageFormat, tuple[int, ...]]:
    groups, remainder = divmod(heads, kv_heads)
    scale_tail = (_ceil_div(width, 64), 2)
    if remainder == 0 and groups * max_query <= _QFA_GROUP_QUERY_LIMIT:
        return "N2TGD", (kv_heads, tokens, groups, *scale_tail)
    return "TND", (tokens, heads, *scale_tail)


@dataclass(frozen=True, slots=True)
class _TileWork:
    useful_pairs: int
    issued_pairs: int
    kv_rows: int
    probability_rows: int
    fixpipe_score_bytes: int
    fixpipe_output_bytes: int
    page_reads: int
    value_scale_groups: int
    qk_cube_cells: int
    pv_cube_cells: int
    pv_accumulator_rows: int
    rectangle_commands: tuple[tuple[int, int, int, int], ...]
    score_tiles: frozenset[tuple[int, int]]
    unique_kv_rows: int
    unique_pages: int
    unique_value_scale_groups: int


def _visible(lo: int, hi: int, kv: int, window: int, causal: bool) -> tuple[int, int]:
    radius = window - 1
    start = max(0, lo - radius) if window else 0
    stop = hi if causal else min(kv, hi + radius) if window else kv
    return start, stop


def _ramp_sum(start: int, stop: int, limit: int) -> int:
    """Sum min(i, limit) for start <= i < stop."""
    linear_end = max(start, min(stop, limit))
    return (linear_end - start) * (start + linear_end - 1) // 2 + (stop - linear_end) * limit


def _tiles(
    spec: AttentionKernelSpec, q: int, kv: int, *, page: int, s2: int, reduction_quantum: int,
    s1: int = _FIA_TILE, merge_group: bool = True,
) -> _TileWork:
    """Collapse the inner S2 loop into interval lengths and tile counts."""
    if q <= 0 or kv < 0 or (q > kv and (spec.causal or spec.window_size)):
        raise ValueError(f"attention_sequence_geometry_invalid:{q}:{kv}")
    streams = spec.num_kv_heads if merge_group else spec.num_q_heads
    group = spec.num_q_heads // streams
    useful = q * kv if not spec.causal else q * (2 * kv - q + 1) // 2
    if spec.window_size:
        radius = spec.window_size - 1
        useful = q + _ramp_sum(kv - q, kv, radius)
        if not spec.causal:
            useful += _ramp_sum(0, q, radius)
    issued = loaded = row_visits = scores = outputs = pages = value_scales = 0
    qk_cells = pv_cells = pv_accumulator_rows = 0
    rectangle_commands = []
    score_tiles: set[tuple[int, int]] = set()
    shared_boundary = lcm(page, s2) if page else 0
    # Each KV head addresses its own Q-head group. S1 rows may end mid-token.
    for row in range(0, q * group, s1):
        rows = min(s1, q * group - row)
        first_q = kv - q + row // group
        last_q = kv - q + _ceil_div(row + rows, group)
        lo, hi = _visible(first_q, last_q, kv, spec.window_size, spec.causal)
        start = lo // s2 * s2
        stop = min(kv, _ceil_div(hi, s2) * s2)
        tiles = _ceil_div(stop - start, s2)
        n = stop - start
        full, tail = divmod(n, s2)
        cube_m = _align(rows, _CUBE_FRACTAL)
        pv_accumulator_rows += cube_m * tiles
        qk_cells += cube_m * (full * _align(s2, _CUBE_FRACTAL) + _align(tail, _CUBE_FRACTAL))
        pv_cells += cube_m * (full * _align(s2, reduction_quantum) + _align(tail, reduction_quantum))
        if full:
            score_tiles.add((cube_m, _align(s2, _CUBE_FRACTAL)))
        if tail:
            score_tiles.add((cube_m, _align(tail, _CUBE_FRACTAL)))
        issued += rows * n
        loaded += n
        row_visits += rows * tiles
        scores += _align(rows, 2) * (full * _align(s2, 8) + _align(tail, 8)) * 4
        outputs += _align(rows, 2) * _align(spec.v_head_dim, 8) * 4 * tiles
        commands = 0
        if page:
            touched = _ceil_div(stop, page) - start // page
            # A page command ends at either boundary. Count coincident ends once.
            shared_ends = (stop - 1) // shared_boundary - start // shared_boundary
            commands = touched + tiles - 1 - shared_ends
            pages += touched
        rectangle_commands.append((tiles, commands, rows, rows * n))
        value_scales += _ceil_div(stop, _QFA_SCALE_GROUP) - start // _QFA_SCALE_GROUP
    # Consecutive query rows have overlapping or adjacent visible intervals.
    lo, hi = _visible(kv - q, kv, kv, spec.window_size, spec.causal)
    union_start = lo // s2 * s2
    union_end = min(kv, _align(hi, s2))
    return _TileWork(useful * spec.num_q_heads, issued * streams,
                     loaded, row_visits * streams,
                     scores * streams, outputs * streams, pages, value_scales,
                     qk_cells * streams, pv_cells * streams,
                     pv_accumulator_rows * streams,
                     tuple(rectangle_commands), frozenset(score_tiles),
                     union_end - union_start,
                     _ceil_div(union_end, page) - union_start // page if page else 0,
                     _ceil_div(union_end, _QFA_SCALE_GROUP) - union_start // _QFA_SCALE_GROUP)


def _command_depths(
    tiled: tuple[tuple[int, _TileWork], ...], kv_heads: int, owners: int,
) -> tuple[int, int, int]:
    """Replay round-robin S1 ownership using one period per repeated shape."""
    if not owners:
        return 0, 0, 0
    s2_by_owner = [0] * owners
    page_by_owner = [0] * owners
    cells_by_owner = [0] * owners
    offset = 0
    for requests, tile in tiled:
        rectangles = len(tile.rectangle_commands)
        repetitions = requests * kv_heads
        period = owners // gcd(rectangles, owners)
        full_periods, tail = divmod(repetitions, period)
        for index in range(min(period, repetitions)):
            repeats = full_periods + (index < tail)
            for row, (s2, page, _, cells) in enumerate(tile.rectangle_commands):
                owner = (offset + index * rectangles + row) % owners
                s2_by_owner[owner] += repeats * s2
                page_by_owner[owner] += repeats * page
                cells_by_owner[owner] += repeats * cells
        offset = (offset + repetitions * rectangles) % owners
    return max(s2_by_owner), max(page_by_owner), max(cells_by_owner)


def _split_depths(
    tiled: tuple[tuple[int, _TileWork], ...], kv_heads: int, owners: int, s2: int,
) -> tuple[int, int, int, int, int, int]:
    """Cut the host's contiguous (request, N2, M, S2) itinerary across AICs."""
    commands = tuple(command for count, tile in tiled for _ in range(count * kv_heads)
                     for command in tile.rectangle_commands)
    total_tiles = sum(tiles for tiles, _, _, _ in commands)
    depth = _ceil_div(total_tiles, owners)
    occupied = page_depth = pages_on_owner = split_rows = partial_rows = 0
    critical = owner_cells = 0
    for tiles, pages, rows, cells in commands:
        remaining = tiles
        cuts = 0
        while remaining:
            take = min(remaining, depth - occupied)
            # Page commands follow S2. A cut never combines commands from two tiles.
            pages_on_owner += _ceil_div(pages * take, tiles)
            # A cut through one rectangle preserves the actual width of its
            # final tile. A core may also own the start of the next rectangle.
            issued = min(cells, take * rows * s2)
            cells -= issued
            owner_cells += issued
            occupied += take
            remaining -= take
            if occupied == depth:
                page_depth = max(page_depth, pages_on_owner)
                critical = max(critical, owner_cells)
                occupied = pages_on_owner = owner_cells = 0
                if remaining:
                    split_rows += rows
                    cuts += 1
        if cuts:
            partial_rows += (cuts + 1) * rows
    return (_ceil_div(total_tiles, depth), depth, max(page_depth, pages_on_owner), split_rows, partial_rows,
            max(critical, owner_cells))


def _fai_fd_depths(
    active: tuple[tuple[int, int], ...],
    plan: Arch22FaiFdPlan,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    page: int,
    s2: int,
) -> tuple[int, int, int, int, int, int]:
    """Derive exact per-core S2/page depths and critical cells from Arch22 FAI FD spans."""
    group = num_q_heads // num_kv_heads
    shared_boundary = lcm(page, s2) if page else 0
    s2_depth = page_depth = critical_cells = 0
    for span in plan.core_spans:
        core_s2 = core_pages = core_cells = 0
        for b_idx in range(span.start_batch, span.end_batch + 1):
            q_len, kv_len = active[b_idx]
            raw_qn_tile = (
                ((ARCH22_FAI_FD_Q_TILE // q_len) // ARCH22_FAI_FD_N_SPLIT_HELPER)
                * ARCH22_FAI_FD_N_SPLIT_HELPER
                if q_len > 0 else ARCH22_FAI_FD_Q_TILE
            )
            q_n_tile = max(1, min(raw_qn_tile, group))
            q_n_blocks_per_group = _ceil_div(group, q_n_tile)
            q_n_blocks = q_n_blocks_per_group * num_kv_heads
            q_s_blocks = _ceil_div(q_len, ARCH22_FAI_FD_Q_TILE) if q_len > 0 else 1
            k_s_blocks = _ceil_div(kv_len, s2) if kv_len > 0 else 0
            c_sn1 = span.start_n1 if b_idx == span.start_batch else 0
            c_en1 = span.end_n1 if b_idx == span.end_batch else q_n_blocks - 1
            for n1_idx in range(c_sn1, c_en1 + 1):
                n1_in_group = n1_idx % q_n_blocks_per_group
                head_start = n1_in_group * q_n_tile
                head_count = min(head_start + q_n_tile, group) - head_start
                c_ss1 = span.start_s1 if (b_idx == span.start_batch and n1_idx == span.start_n1) else 0
                c_es1 = span.end_s1 if (b_idx == span.end_batch and n1_idx == span.end_n1) else q_s_blocks - 1
                for s1_idx in range(c_ss1, c_es1 + 1):
                    q_start = s1_idx * ARCH22_FAI_FD_Q_TILE
                    q_rows = min(q_start + ARCH22_FAI_FD_Q_TILE, q_len) - q_start
                    c_ss2 = (
                        span.start_s2
                        if (b_idx == span.start_batch and n1_idx == span.start_n1 and s1_idx == span.start_s1)
                        else 0
                    )
                    c_es2 = (
                        span.end_s2
                        if (b_idx == span.end_batch and n1_idx == span.end_n1 and s1_idx == span.end_s1)
                        else k_s_blocks
                    )
                    covered = max(0, c_es2 - c_ss2)
                    if not covered:
                        continue
                    tok_start = c_ss2 * s2
                    tok_stop = min(kv_len, c_es2 * s2)
                    tok_count = max(0, tok_stop - tok_start)
                    core_s2 += covered
                    core_cells += q_rows * head_count * tok_count
                    if page and tok_count > 0:
                        touched = _ceil_div(tok_stop, page) - tok_start // page
                        shared_ends = (tok_stop - 1) // shared_boundary - tok_start // shared_boundary
                        core_pages += touched + covered - 1 - shared_ends
        s2_depth = max(s2_depth, core_s2)
        page_depth = max(page_depth, core_pages)
        critical_cells = max(critical_cells, core_cells)
    return (
        plan.used_cores, s2_depth, page_depth,
        plan.split_rows, plan.partial_rows, critical_cells,
    )


def _strided_kv_rate(hw: ResolvedHardwareEnv, row_bytes: int, stride_bytes: int) -> float | None:
    points = tuple(sorted(
        (p.stride_bytes, p.bps_p50) for p in hw.primitive_binding.strided_cold_surface
        if p.l2_cached and p.row_bytes == row_bytes
    ))
    if not points:
        return None
    if stride_bytes <= points[0][0]:
        return points[0][1]
    if stride_bytes >= points[-1][0]:
        return points[-1][1]
    for (lo, low_rate), (hi, high_rate) in pairwise(points):
        if hi > lo and lo <= stride_bytes <= hi:
            fraction = log2(stride_bytes / lo) / log2(hi / lo)
            return low_rate + fraction * (high_rate - low_rate)
    return points[-1][1]


def _s2_batch(
    stage: LeafStageSpec, start: int, stop: int, depth: int, *, periodic: bool = False,
    work_partition: tuple[int, int, int] | None = None,
) -> LeafStageSpec:
    """Partition S2 work while preserving command setup and the byte ledger."""
    lo, hi, total = work_partition if work_partition is not None else (start, stop, depth)

    def share(amount: int | float) -> int:
        if periodic:
            unit, tail = divmod(int(amount), depth)
            return unit + (tail if stop == depth else 0)
        return int(amount) * hi // total - int(amount) * lo // total

    work = stage.work
    vector = share(work.aiv_ops)
    accesses = []
    for access in stage.hbm_accesses:
        sector = access.sector_bytes
        hit = share(access.hit_bytes // sector) * sector
        miss = share(access.miss_bytes // sector) * sector
        # Charge sector padding to the last batch with a transfer.
        aligned = hit + miss
        if aligned:
            total_pad = access.aligned_bytes - access.logical_bytes
            if total_pad < aligned:
                padding = total_pad if stop == depth else 0
                logical = aligned - padding
            else:
                logical = min(aligned, share(access.logical_bytes))
            accesses.append(replace(access, logical_bytes=logical, aligned_bytes=aligned,
                                    hit_bytes=hit, miss_bytes=miss, dram_service_bytes=miss,
                                    l2_hits_on_copy_pipe=access.l2_hits_on_copy_pipe and hit > 0))
    return replace(stage, stage_id=f"{stage.stage_id}_next" if start and not periodic else stage.stage_id,
                   hbm_accesses=tuple(accesses), latency_ms=stage.latency_ms * (stop - start) / depth,
                   work=ResourceWorkTerms(
                       aic_flops=tuple((dtype, share(flops)) for dtype, flops in work.aic_flops),
                       aiv_ops=vector, aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
                       mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                       fixpipe_bytes=share(work.fixpipe_bytes),
                       hbm_read_bytes=sum(a.miss_bytes for a in accesses if a.direction == "read"),
                       hbm_write_bytes=sum(a.miss_bytes for a in accesses if a.direction == "write"),
                   ))


def _total(stages: list[LeafStageSpec], precision: ComputePrecision) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    cube = sum(term.total_aic_flops for term in work)
    vector = sum(term.total_aiv_ops for term in work)
    return ResourceWorkTerms(
        aic_flops=((precision, cube),) if cube else (), aiv_ops=vector,
        aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=sum(item.mte1_bytes for item in work),
        mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(item.mte3_bytes for item in work) + sum(
            a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"),
        fixpipe_bytes=sum(item.fixpipe_bytes for item in work) + sum(
            a.aligned_bytes for a in accesses if a.copy_pipe == "fixpipe"),
        hbm_read_bytes=sum(item.hbm_read_bytes for item in work),
        hbm_write_bytes=sum(item.hbm_write_bytes for item in work),
        l2_bytes=sum(a.hit_bytes for a in accesses), hccl_bytes=sum(item.hccl_bytes for item in work),
    )


def _s2_stream_caps(stages: list[LeafStageSpec]) -> tuple[PipeCapTerm, ...]:
    """Serialize demand on each shared pipe at its command-specific rates."""
    capped_times: defaultdict[PipeCapTarget, float] = defaultdict(float)
    amounts: defaultdict[PipeCapTarget, float] = defaultdict(float)
    for stage in stages:
        for cap in stage.caps:
            amount: float = sum(
                access.dram_service_bytes if cap.pipe == "hbm_r" else access.aligned_bytes
                for access in stage.hbm_accesses
                if (access.direction == "read" if cap.pipe == "hbm_r" else access.copy_pipe == cap.pipe)
            )
            if cap.pipe == "fixpipe":
                amount += stage.work.fixpipe_bytes
            amounts[cap.pipe] += amount
            capped_times[cap.pipe] += amount / cap.max_rate
    return tuple(PipeCapTerm(pipe, amount / capped_times[pipe]) for pipe, amount in amounts.items() if amount)


def _prefill_s2_pipeline(
    body: list[LeafStageSpec], depth: int, precision: ComputePrecision, *, critical_cells: int, tile_cells: int,
    sync_indices: frozenset[int] = frozenset(),
) -> list[LeafStageSpec]:
    """Represent the preload ring with a fill, steady state and drain."""
    fill = _FIA_PREFILL_PRELOAD_SLOTS - 1
    stop = depth - fill
    # A partial S1 or S2 tile issues a command but occupies only part of a
    # full slot's work. Size the prologue and epilogue in full-tile cells.
    fill_cells = min(fill * tile_cells, critical_cells // 2)
    stop_cells = critical_cells - fill_cells
    warm = [_s2_batch(stage, 0, fill, depth, work_partition=(0, fill_cells, critical_cells)) for stage in body]
    steady = [_s2_batch(stage, fill, stop, depth, work_partition=(fill_cells, stop_cells, critical_cells))
              for stage in body]
    drain = [_s2_batch(stage, stop, depth, depth, work_partition=(stop_cells, critical_cells, critical_cells))
             for stage in body]
    work = _total(steady, precision)
    accesses = tuple(access for stage in steady for access in stage.hbm_accesses)
    # C1 and C2 use the same Cube and Fixpipe, and Vec1 and Vec2 use the
    # same AIVs. Their demand sums on each pipe while the pipes overlap.
    pipeline = LeafStageSpec(
        "s2_pipeline", replace(work, l2_bytes=0), hbm_accesses=accesses,
        placement=tuple({place: None for stage in steady for place in stage.placement}),
        caps=_s2_stream_caps(steady),
        latency_ms=max(
            sum(stage.latency_ms for idx, stage in enumerate(steady) if idx in sync_indices),
            sum(stage.latency_ms for stage in steady if stage.work.fixpipe_bytes
                or any(access.copy_pipe == "fixpipe" for access in stage.hbm_accesses)),
            max(stage.latency_ms for stage in steady),
        ),
        latency_from_first_service=True,
    )
    return warm + [pipeline] + drain


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(p.port_name == name for p in ports)), EMPTY_SLOT)


def _kv_rms_rope_cache_program(
    op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv,
) -> LeafExecutionProgram:
    abi = op.validate_executable_abi()
    if not hw.microarch.present or abi.aclnn_symbol != cann_symbols.KvRmsNormRopeCacheV2:
        raise ModelingError("kv_rms_rope_cache_requires_bound_device")
    arch = hw.microarch.value
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    kv, gamma, cos, sin, slots, rope, latent = op.input_ports
    rows = spec.tokens
    norm_width, rope_width = latent.logical_shape[-1], rope.logical_shape[-1]
    reads = tuple(
        DirectionalHbmAccess(die, "read", size, _align(size, sector), 0, _align(size, sector),
                             sector, _align(size, sector), "mte2_aiv", operand_port=Slot.of(PortName(port.port_name)))
        for port in (kv, gamma, cos, sin, slots) if (size := port.payload_bytes)
    )
    writes = tuple(
        DirectionalHbmAccess(die, "write", size, _align(size, sector), 0, _align(size, sector),
                             sector, _align(size, sector), "mte3")
        for width in (norm_width, rope_width) if (size := ceil(rows * width * dtype_bytes(spec.cache_dtype)))
    )
    additions, reductions, reciprocal_roots = rms_work(rows, norm_width)
    rotation = _ROPE_OPS_PER_ELEMENT * rows * rope_width
    operations = additions + reductions + reciprocal_roots + rotation
    read_bytes = sum(access.aligned_bytes for access in reads)
    write_bytes = sum(access.aligned_bytes for access in writes)
    stages = [
        LeafStageSpec("load_projection_and_coefficients", ResourceWorkTerms(hbm_read_bytes=read_bytes), hbm_accesses=reads),
        LeafStageSpec("normalize_and_rotate", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", operations),))),
        LeafStageSpec("write_slots", ResourceWorkTerms(hbm_write_bytes=write_bytes), hbm_accesses=writes),
    ]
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
            hbm_read_bytes=read_bytes, hbm_write_bytes=write_bytes, l2_miss_bytes=read_bytes + write_bytes,
        ),
    )


def _gbsa_selected_pairs(sequences: tuple[tuple[int, int], ...], causal: bool, limit: int) -> int:
    total = 0
    for q, kv in sequences:
        if q <= 0 or kv <= 0:
            continue
        if not causal:
            total += q * (min(kv, limit) if limit else kv)
            continue
        ctx = max(0, kv - q)
        if not limit or ctx + q <= limit:
            total += q * ctx + q * (q + 1) // 2
        elif ctx >= limit:
            total += q * limit
        else:
            tri = limit - ctx
            total += tri * ctx + tri * (tri + 1) // 2 + (q - tri) * limit
    return total


def _gbsa_io_breakdown(
    op: PhysicalKernelOp, spec: AttentionKernelSpec, pairs: int,
) -> tuple[int, int, int, int, int, int]:
    """Derive rank-local GBSA (query, kv, selection, write) bytes, kv_rows and page_size."""
    out_bytes = ceil(spec.query_tokens * spec.num_q_heads * spec.v_head_dim * dtype_bytes(spec.output_dtype))
    lse_bytes = spec.query_tokens * spec.num_q_heads * _FP32_BYTES if spec.return_lse else 0
    write = out_bytes + lse_bytes if spec.query_tokens else 0
    paged = spec.paged
    page_size = paged.value.page_size if (paged.present and paged.value.page_size > 0) else _FIA_TILE
    if not (spec.query_tokens and pairs):
        return 0, 0, 0, write, 0, page_size
    query_bytes = ceil(spec.query_tokens * spec.num_q_heads * spec.head_dim * dtype_bytes(spec.query_dtype))
    sel_ports = tuple(
        p for p in op.input_ports
        if p.dtype in {DTypeCode.INT32, DTypeCode.INT64} and len(p.logical_shape) >= _GBSA_SELECTION_MIN_RANK
    )
    selection_bytes = (
        ceil(op.logical_attrs.selection_index_read_bytes.value) if op.logical_attrs.selection_index_read_bytes.present
        else sum(
            p.logical_shape[0] * (p.logical_shape[-1] - _GBSA_QSA_RESIDUAL_SLOTS) * ceil(dtype_bytes(p.dtype))
            if (len(p.logical_shape) == _GBSA_SELECTION_MIN_RANK and p.logical_shape[-1] > _GBSA_QSA_RESIDUAL_SLOTS
                and p.logical_shape[-1] % _GBSA_QSA_POOL_RATIO == _GBSA_QSA_RESIDUAL_SLOTS)
            else p.physical_bytes for p in sel_ports
        )
    )
    kv_row_bytes = spec.num_kv_heads * (spec.head_dim + spec.v_head_dim) * dtype_bytes(spec.kv_dtype)
    if paged.present and paged.value.selection_lists:
        kv_rows = len({addr for rows in paged.value.selection_lists for addr in rows})
    elif spec.sequences:
        if paged.present and paged.value.selected_tokens.present:
            sel_limit = paged.value.selected_tokens.value
        elif pairs >= _gbsa_selected_pairs(spec.sequences, spec.causal, 0):
            sel_limit = 0
        else:
            lo, hi = 1, max((kv for _, kv in spec.sequences), default=1)
            while lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (mid + 1, hi) if _gbsa_selected_pairs(spec.sequences, spec.causal, mid) < pairs else (lo, mid)
            sel_limit = lo
        per_seq = [
            sum(min(min(kv, max(0, kv - q) + min(q, (t + 1) * _FIA_TILE)), sel_limit) if sel_limit
                else min(kv, max(0, kv - q) + min(q, (t + 1) * _FIA_TILE)) for t in range(_ceil_div(q, _FIA_TILE)))
            if spec.causal else _ceil_div(q, _FIA_TILE) * (min(kv, sel_limit) if sel_limit else kv)
            for q, kv in spec.sequences if q > 0 and kv > 0
        ]
        # Sum selected KV rows across every active sequence in the batch.
        kv_rows = sum(per_seq)
    else:
        kv_rows = pairs
    return query_bytes, ceil(kv_rows * kv_row_bytes), selection_bytes, write, kv_rows, page_size


def _gbsa_io_bytes(op: PhysicalKernelOp, spec: AttentionKernelSpec, pairs: int) -> tuple[int, int]:
    """Derive rank-local GBSA read and write byte totals from spec geometry and bound ports."""
    query_bytes, kv_bytes, selection_bytes, write, _, _ = _gbsa_io_breakdown(op, spec, pairs)
    return query_bytes + kv_bytes + selection_bytes, write


def _gbsa_stage_caps(
    spec: AttentionKernelSpec,
    hw: ResolvedHardwareEnv,
    *,
    block_dim: int,
    active_aivs: tuple[int, ...],
    read: int,
    softmax_ops: int,
    sector: int,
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
    load_caps = (PipeCapTerm("hbm_r", hbm_r_rate / _MS_PER_SECOND),) if read else ()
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
        softmax_per_aiv = _GBSA_SOFTMAX_OPS_PER_SCORE / (
            (_GBSA_SOFTMAX_OPS_PER_SCORE - 1) / alu_rate + 1 / sfu_rate
        )
    else:
        softmax_per_aiv = alu_rate or sfu_rate
    softmax_caps = (
        (PipeCapTerm("aiv", softmax_per_aiv * len(active_aivs) / _MS_PER_SECOND),)
        if (softmax_per_aiv and softmax_ops) else ()
    )
    _ = sector
    return hbm_r_rate, load_caps, load_setup_ms, fixpipe_setup_ms, fixpipe_in_bps, fixpipe_out_bps, softmax_caps


def _gbsa_build_stages(
    spec: AttentionKernelSpec,
    hw: ResolvedHardwareEnv,
    *,
    precision: ComputePrecision,
    die: int,
    qk: int,
    pv: int,
    scores: int,
    softmax_ops: int,
    output_elems: int,
    query_bytes: int,
    kv_bytes: int,
    read: int,
    write: int,
    kv_rows: int,
    blocks_per_q: int,
    s2_steps: int,
    active_aics: tuple[int, ...],
    active_aivs: tuple[int, ...],
    paired_mix: bool,
) -> tuple[list[LeafStageSpec], int]:
    """Emit all GBSA compute, gather-read, GM workspace handoff, and P13 sync stages."""
    arch = hw.microarch.value
    sector = arch.l2_sector_bytes
    block_dim = len(active_aics)
    read_aligned, write_aligned = _align(read, sector), _align(write, sector)
    has_l2_service = any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s)
    l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if has_l2_service else 0

    def placements(*uses: tuple[PipeName, tuple[int, ...]]) -> tuple[PipePlacement, ...]:
        return tuple(PipePlacement(pipe, units) for pipe, units in uses if units)

    kv_elem, q_elem = dtype_bytes(spec.kv_dtype), dtype_bytes(spec.query_dtype)
    k_bytes = ceil(kv_rows * spec.num_kv_heads * spec.head_dim * kv_elem)
    v_bytes = max(0, kv_bytes - k_bytes)
    score_bytes, prob_bytes, pv_bytes = scores * _FP32_BYTES, ceil(scores * q_elem), output_elems * _FP32_BYTES
    hbm_r_rate, load_caps, load_setup_ms, fixpipe_setup_ms, fixpipe_in_bps, fixpipe_out_bps, softmax_caps = (
        _gbsa_stage_caps(
            spec, hw, block_dim=block_dim, active_aivs=active_aivs,
            read=read, softmax_ops=softmax_ops, sector=sector,
        )
    )

    def fixpipe_caps(payload_bytes: int, *, to_gm: bool) -> tuple[PipeCapTerm, ...]:
        if not payload_bytes:
            return ()
        delivered = _align(payload_bytes, sector) if to_gm else payload_bytes
        return (PipeCapTerm(
            "fixpipe", fixpipe_transfer_rate(payload_bytes, delivered, fixpipe_in_bps, fixpipe_out_bps) / _MS_PER_SECOND,
        ),)

    via_gm = not paired_mix
    pv_via_gm = via_gm or spec.v_head_dim > _FIA_GQA_WIDTH
    prob_via_gm = not arch.has_ub_to_l1
    gbsa_workspace_bytes = (
        block_dim * _GBSA_WORKSPACE_BLOCK_ELEMS
        * (_GBSA_WORKSPACE_FP32_SLOTS * _FP32_BYTES + ceil(q_elem)) * _GBSA_TRIPLE_BUFFERS
    ) if (via_gm or pv_via_gm or prob_via_gm) else 0
    workspace_fits_l2 = l2_capacity > 0 and (gbsa_workspace_bytes + read_aligned) <= l2_capacity
    intra_block = (
        hw.soc_arch == "A5" and paired_mix and hw.dispatch_envelope.present
        and hw.dispatch_envelope.value.mode4_supported
    )
    sync_band = "mode4_intra_block_ns" if intra_block else "mode2_paired_ns"
    paired_sync_ms = hw.primitive_band("P13_crosscore_sync", sync_band).value_or(0.0) / _NS_PER_MS
    barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / _NS_PER_MS

    def ws_access(size: int, *, write_dir: bool, pipe: PipeName) -> tuple[DirectionalHbmAccess, ...]:
        if not size:
            return ()
        aligned = _align(size, sector)
        hit = aligned if workspace_fits_l2 else 0
        miss = aligned - hit
        return (DirectionalHbmAccess(die, "write" if write_dir else "read", size, aligned, hit, miss, sector, miss, pipe),)

    score_ws_writes = ws_access(score_bytes, write_dir=True, pipe="fixpipe") if via_gm else ()
    score_ws_reads = ws_access(score_bytes, write_dir=False, pipe="mte2_aiv") if via_gm else ()
    prob_ws_writes = ws_access(prob_bytes, write_dir=True, pipe="mte3") if prob_via_gm else ()
    prob_ws_reads = ws_access(prob_bytes, write_dir=False, pipe="mte2_aic") if prob_via_gm else ()
    pv_ws_writes = ws_access(pv_bytes, write_dir=True, pipe="fixpipe") if pv_via_gm else ()
    pv_ws_reads = ws_access(pv_bytes, write_dir=False, pipe="mte2_aiv") if pv_via_gm else ()
    handoff_sync_ms = s2_steps * paired_sync_ms * (_GBSA_GM_HANDOFF_SYNC_WEIGHT if via_gm else 1.0)
    spill_read_cap = (PipeCapTerm("hbm_r", hbm_r_rate / _MS_PER_SECOND),) if not workspace_fits_l2 else ()
    stages: list[LeafStageSpec] = [
        LeafStageSpec(
            "load_sparse_operands", ResourceWorkTerms(hbm_read_bytes=read_aligned),
            latency_ms=s2_steps * load_setup_ms,
            placement=placements(("mte2_aic", active_aics)) if read else (),
            hbm_accesses=(
                DirectionalHbmAccess(die, "read", read, read_aligned, 0, read_aligned, sector, read_aligned, "mte2_aic"),
            ) if read else (),
            caps=load_caps,
        ),
        LeafStageSpec(
            "qk",
            ResourceWorkTerms(
                aic_flops=((precision, qk),), mte1_bytes=query_bytes * max(1, blocks_per_q) + k_bytes,
                fixpipe_bytes=0 if via_gm else score_bytes,
                hbm_write_bytes=sum(a.miss_bytes for a in score_ws_writes),
            ),
            latency_ms=s2_steps * fixpipe_setup_ms + handoff_sync_ms,
            placement=placements(("aic", active_aics), ("mte1", active_aics), ("fixpipe", active_aics)),
            hbm_accesses=score_ws_writes, caps=fixpipe_caps(score_bytes, to_gm=via_gm),
        ),
    ]
    if score_ws_reads:
        stages.append(LeafStageSpec(
            "gbsa_score_workspace_read", ResourceWorkTerms(hbm_read_bytes=sum(a.miss_bytes for a in score_ws_reads)),
            placement=placements(("mte2_aiv", active_aivs)), hbm_accesses=score_ws_reads, caps=spill_read_cap,
        ))
    stages.append(LeafStageSpec(
        "online_softmax",
        ResourceWorkTerms(
            aiv_ops=softmax_ops, aiv_ops_by_dtype=(("fp32", softmax_ops),) if softmax_ops else (),
            mte3_bytes=0 if prob_via_gm else prob_bytes,
            hbm_write_bytes=sum(a.miss_bytes for a in prob_ws_writes),
        ),
        latency_ms=handoff_sync_ms,
        placement=placements(("aiv", active_aivs), *(("mte3", active_aivs),) if prob_bytes else ()),
        hbm_accesses=prob_ws_writes, caps=softmax_caps,
    ))
    if prob_ws_reads:
        stages.append(LeafStageSpec(
            "gbsa_prob_workspace_read", ResourceWorkTerms(hbm_read_bytes=sum(a.miss_bytes for a in prob_ws_reads)),
            placement=placements(("mte2_aic", active_aics)), hbm_accesses=prob_ws_reads, caps=spill_read_cap,
        ))
    stages.append(LeafStageSpec(
        "pv",
        ResourceWorkTerms(
            aic_flops=((precision, pv),), mte1_bytes=prob_bytes + v_bytes,
            fixpipe_bytes=0 if pv_via_gm else pv_bytes,
            hbm_write_bytes=sum(a.miss_bytes for a in pv_ws_writes),
        ),
        latency_ms=s2_steps * fixpipe_setup_ms + handoff_sync_ms,
        placement=placements(("aic", active_aics), ("mte1", active_aics), ("fixpipe", active_aics)),
        hbm_accesses=pv_ws_writes, caps=fixpipe_caps(pv_bytes, to_gm=pv_via_gm),
    ))
    if pv_ws_reads:
        stages.append(LeafStageSpec(
            "gbsa_pv_workspace_read", ResourceWorkTerms(hbm_read_bytes=sum(a.miss_bytes for a in pv_ws_reads)),
            placement=placements(("mte2_aiv", active_aivs)), hbm_accesses=pv_ws_reads, caps=spill_read_cap,
        ))
    stages.append(LeafStageSpec(
        "store_output", ResourceWorkTerms(hbm_write_bytes=write_aligned),
        latency_ms=barrier_ms if (s2_steps and via_gm) else 0.0,
        placement=placements(("mte3", active_aivs)) if write else (),
        hbm_accesses=(
            DirectionalHbmAccess(die, "write", write, write_aligned, 0, write_aligned, sector, write_aligned, "mte3"),
        ) if write else (),
    ))
    return stages, gbsa_workspace_bytes


def _gbsa_program(op: PhysicalKernelOp, spec: AttentionKernelSpec, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
    """Schedule the selected QK and PV work with active-core placement, gather caps, and GM handoffs."""
    abi = op.abi_binding
    if abi.aclnn_symbol != cann_symbols.BlockSparseAttention or abi.abi_id != GBSA_ABI:
        raise ModelingError(f"gbsa_abi_binding_mismatch:{op.occurrence_key}")
    if not hw.microarch.present:
        raise ModelingError("attention_microarchitecture_required")
    arch = hw.microarch.value
    precision = _FIA_PRECISIONS[spec.query_dtype]
    local_pairs = op.logical_attrs.attention_local_pairs
    paged = spec.paged
    pairs = local_pairs.value if local_pairs.present else (
        spec.visible_pairs() if paged.present and (paged.value.selected_tokens.present or paged.value.selection_lists)
        else None
    )
    if pairs is None:
        raise ModelingError(f"gbsa_selected_pairs_required:{op.occurrence_key}")
    qk, pv = attention_matrix_work(pairs, spec.num_q_heads, spec.head_dim, spec.v_head_dim)
    scores = pairs * spec.num_q_heads
    softmax_ops = _GBSA_SOFTMAX_OPS_PER_SCORE * scores
    output_elems = spec.query_tokens * spec.num_q_heads * spec.v_head_dim
    query_bytes, kv_bytes, selection_bytes, write, kv_rows, page_size = _gbsa_io_breakdown(op, spec, pairs)
    read = query_bytes + kv_bytes + selection_bytes
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    total_q = sum(q for q, kv in spec.sequences if q > 0 and kv > 0) if spec.sequences else spec.query_tokens
    base_tasks = max(1, total_q * spec.num_kv_heads)
    exact_q1_head_split = (
        spec.batch_size == 1 and total_q == 1 and spec.num_q_heads == _GBSA_Q1_SPLIT_HEADS
        and spec.num_kv_heads == 1 and spec.head_dim == _FIA_GQA_WIDTH and page_size == _FIA_TILE
        and 0 < pairs <= _GBSA_Q1_SPLIT_TOPK * page_size and len(aics) >= _GBSA_Q1_HEAD_SPLIT_FACTOR
    )
    head_split_factor = _GBSA_Q1_HEAD_SPLIT_FACTOR if exact_q1_head_split else 1
    block_dim = min(len(aics), base_tasks * head_split_factor)
    active_aics = aics[:block_dim]
    aiv_ratio = max(1, arch.aiv_count // arch.aic_count)
    paired_aivs = tuple(aiv for aiv in aivs if aiv // aiv_ratio in active_aics)
    paired_mix = len(paired_aivs) == len(active_aics) * aiv_ratio and arch.has_l0c_to_ub
    active_aivs = paired_aivs if paired_mix else aivs[:min(len(aivs), block_dim * aiv_ratio)]
    sel_per_q = _ceil_div(pairs, max(1, total_q)) if pairs else 0
    blocks_per_q = _ceil_div(sel_per_q, page_size) if pairs else 0
    s2_steps = blocks_per_q * _ceil_div(base_tasks * head_split_factor, block_dim)
    stages, gbsa_workspace_bytes = _gbsa_build_stages(
        spec, hw, precision=precision, die=op.occurrence_key[2], qk=qk, pv=pv, scores=scores,
        softmax_ops=softmax_ops, output_elems=output_elems, query_bytes=query_bytes, kv_bytes=kv_bytes,
        read=read, write=write, kv_rows=kv_rows, blocks_per_q=blocks_per_q, s2_steps=s2_steps,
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
        useful_flops=Metric.present(((precision, qk + pv),)),
    )


def _fia_query_layout(op: PhysicalKernelOp, spec: AttentionKernelSpec, *, native_c8: bool, qfa: bool) -> str:
    """Resolve the FIA query layout from bound attributes, ports, and KV format."""
    if op.logical_attrs.input_layout.present and op.logical_attrs.input_layout.value in _FIA_QUERY_LAYOUTS:
        return str(op.logical_attrs.input_layout.value)
    for port in op.input_ports:
        if port.port_name in {"query", "q"} and port.storage_format in _FIA_QUERY_LAYOUTS:
            return str(port.storage_format)
    if native_c8:
        return "BNSD"
    if not qfa and spec.kv_layout in _FIA_QUERY_LAYOUTS:
        return str(spec.kv_layout)
    return "TND"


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
        qfa = spec.fa_quant_mode == "mxfp8_qfa"
        expected_symbols = {_QFA_ABI} if qfa else FIA_ABIS
        if abi.aclnn_symbol not in expected_symbols or qfa != (implementation in _QFA_IMPLEMENTATIONS.values()):
            raise ValueError(f"attention_abi_does_not_match_quant_mode:{implementation}:{spec.fa_quant_mode}")
        if spec.phase == "mixed" and not qfa and op.capture_mode == "eager" and hw.soc_arch == "A5":
            raise ValueError("attention_mixed_eager_requires_separate_fia_invocations")
        sequence_geometry = spec.sequences
        if not sequence_geometry and spec.query_tokens:
            raise ValueError("attention_rank_local_sequences_required")
        active = tuple((q, kv) for q, kv in sequence_geometry if q and kv)
        max_query = max((q for q, _ in active), default=0)
        gather = implementation == _GATHER_IMPLEMENTATION
        paged = spec.paged.value if spec.paged.present else None
        page = paged.page_size if paged is not None else (
            _QFA_KERNEL_PAGE if qfa else _FIA_TILE if spec.kv_layout in _PAGED else 0
        )
        if qfa and page % _QFA_KERNEL_PAGE:
            raise ValueError(f"attention_qfa_page_must_be_multiple_of_512:{page}")
        if qfa:
            # The block table always addresses native QFA pages, even with a larger scheduler block.
            page = _QFA_KERNEL_PAGE
        if paged is not None and (paged.selection_lists or paged.selected_tokens.present):
            raise ValueError("attention_sparse_selection_requires_own_leaf")
        s2 = paged.s2_base_size if paged is not None and paged.s2_base_size else _FIA_TILE
        dtype = "mxfp8" if qfa else "bf16" if gather else spec.query_dtype
        if dtype not in _FIA_PRECISIONS:
            raise ModelingError(f"unsupported_dtype:{dtype}")
        precision = _FIA_PRECISIONS[dtype]
        elem_bytes = 1 if qfa else 0.5 if precision == "mxfp4" else dtype_bytes(precision)
        reduction_quantum = int(_CUBE_OPERAND_ROW_BYTES / elem_bytes)
        if not hw.microarch.present:
            raise ValueError("attention_microarchitecture_required")
        arch = hw.microarch.value
        sector = arch.l2_sector_bytes
        has_l2_service = any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s)
        l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if has_l2_service else 0
        die = op.occurrence_key[2]
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        aics = stream.aic_core_partition or tuple(range(arch.aic_count))
        aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        native_c8 = (
            spec.channel_quantization.present and spec.kv_dtype == "int8"
            and spec.kv_layout == "PA_NZ" and not (gather or qfa)
        )
        has_e8m0_kv_scale = any(
            p.port_name in {
                "key_scale", "k_descale", "key_antiquant_scale",
                "value_scale", "v_descale", "value_antiquant_scale",
            }
            and (p.dtype == DTypeCode.FP8_E8M0 or p.scale_plane == "e8m0_block1x32"
                 or p.scale_group_size == _QFA_SCALE_GROUP)
            for p in op.input_ports
        )
        mxfp8_kv = (
            hw.soc_arch == "A5" and not (gather or qfa) and precision in {"bf16", "fp16"}
            and (spec.kv_dtype in _FIA_MXFP8_CACHE or (spec.kv_dtype in _FIA_FP8_CACHE and has_e8m0_kv_scale))
        )
        fp8_kv = (
            hw.soc_arch == "A5" and not (gather or qfa) and precision in {"bf16", "fp16"}
            and (spec.kv_dtype in _FIA_FP8_CACHE or spec.kv_dtype in _FIA_MXFP8_CACHE)
        )
        antiquant = precision in {"bf16", "fp16"} and (native_c8 or fp8_kv)
        native = None
        legacy_s1 = False
        merge_group = True
        s1 = _FIA_TILE
        # Arch22 nonquant TND tiling packs G and S1 in one M rectangle.
        # Size the modeled QK/PV tile against the L0C accumulator capacity.
        arch22_prefill = (
            hw.soc_arch in {"A2", "A3"} and spec.phase == "prefill" and spec.kv_layout == "TND"
            and spec.causal and not (spec.window_size or page or qfa or gather or antiquant)
            and max_query >= _FIA_TILE and spec.num_q_heads >= spec.num_kv_heads
            and spec.head_dim == spec.v_head_dim == _FIA_GQA_WIDTH and precision in {"bf16", "fp16"}
            and spec.kv_dtype.casefold() in {"bf16", "fp16"}
        )
        if arch22_prefill:
            s1 = min(_ARCH22_FIA_PREFILL_GROUP_ROWS, arch.l0c_bytes // (max(s2, spec.v_head_dim) * _FP32_BYTES))
            s1 = max(_FIA_TILE, s1 // _CUBE_FRACTAL * _CUBE_FRACTAL)
        decode_schedule = (spec.phase == "decode" and 0 < max_query <= _FIA_DECODE_QUERY_LIMIT
                           and not (qfa or gather))
        use_native = bool(active and not gather and not (paged and paged.s2_base_size))
        fia_layout = _fia_query_layout(op, spec, native_c8=native_c8, qfa=qfa)
        sinks = bool(paged and paged.has_sinks) or any(
            p.port_name in {"learnable_sink", "learnable_sink_input", "sinks"} for p in op.input_ports
        )
        if (use_native and hw.soc_arch == "A5"
                and (qfa or antiquant or (precision in {"bf16", "fp16"} and spec.kv_dtype in {"bf16", "fp16"}))):
            native = resolve_arch35_fia_gqa_tiling(
                sequences=active, num_heads=spec.num_q_heads, num_kv_heads=spec.num_kv_heads,
                head_dim=spec.head_dim, v_head_dim=spec.v_head_dim, block_size=page,
                paged=bool(page), aic_count=len(aics), l2_bytes=arch.l2_bytes,
                causal=spec.causal, window=spec.window_size, sinks=sinks, antiquant=antiquant,
                mxfp8=qfa, qfa_merge=implementation == _QFA_IMPLEMENTATIONS["N2TGD"],
                dtype=precision, layout=fia_layout, is_decode=spec.phase == "decode",
            )
            s1, s2 = native.m_tile, native.s2_tile
            merge_group = native.merge_group
            legacy_s1 = native.legacy and not (native.s1_out_split or antiquant)
            # CANN SplitDequant runs CheckFlashDecode for single-query IFA without the PFA-merge gate.
            if (antiquant and not qfa and max_query == 1 and not (spec.window_size or sinks)
                    and not native.fd_enabled):
                group_g = spec.num_q_heads // spec.num_kv_heads
                outer_rows = native.ub_souter_rows or max(1, native.m_tile // 2)
                max_kv = max(kv for _, kv in active)
                eff_s2 = _align(max_kv, page) if page else max_kv
                batch_heads = len(active) * spec.num_kv_heads
                loop_count = batch_heads * _ceil_div(group_g, outer_rows)
                if (max_kv >= 2 * native.s2_tile
                        and loop_count < _ARCH35_ANTIQUANT_FD_BN_RATIO * len(aics)
                        and (group_g == 1 or max_kv >= _ARCH35_ANTIQUANT_FD_GQA_MIN_KV)):
                    kv_split_limit = max(_ARCH35_ANTIQUANT_FD_MIN_SPLIT, native.s2_tile)
                    fd_splits = max(1, min(len(aics) // max(1, loop_count), eff_s2 // kv_split_limit))
                    if fd_splits > 1:
                        fd_blocks = batch_heads * _ceil_div(group_g, native.m_tile)
                        fd_cores = min(len(aics), fd_blocks * fd_splits)
                        fd_vecs = min(fd_cores * 2, len(active) * spec.num_q_heads)
                        native = replace(
                            native, used_cores=fd_cores, fd_splits_per_row=fd_splits,
                            fd_enabled=True, fd_used_vec_num=fd_vecs,
                        )
        elif (use_native and hw.soc_arch in {"A2", "A3"}
              and (spec.phase == "decode" or max_query <= _FIA_DECODE_QUERY_LIMIT)
              and precision in {"bf16", "fp16"} and not qfa and page):
            sparse_mode = (
                op.logical_attrs.sparse_mode.value if op.logical_attrs.sparse_mode.present
                else (ARCH22_SPARSE_MODE_BAND if spec.window_size > 0
                      else _ARCH22_SPARSE_MODE_CAUSAL if spec.causal else 0)
            )
            has_pse_shift = any(p.port_name in {"pse_shift", "pseShift"} for p in op.input_ports)
            full_mask = sparse_mode == ARCH22_SPARSE_MODE_ALL_MASK or has_pse_shift
            has_rope_split = (
                op.logical_attrs.qk_rope_head_dim.value_or(0) > 0
                or any(p.port_name in {"query_rope", "key_rope"} for p in op.input_ports)
            )
            rope_head_dim = op.logical_attrs.qk_rope_head_dim.value_or(1 if has_rope_split else 0)
            min_q_seqlen = min((q for q, _ in sequence_geometry), default=0)
            native = resolve_arch22_fia_gqa_tiling(
                sequences=active, num_heads=spec.num_q_heads, num_kv_heads=spec.num_kv_heads,
                head_dim=spec.head_dim, v_head_dim=spec.v_head_dim,
                block_size=page, paged=bool(page), aic_count=len(aics),
                layout=fia_layout, is_decode=spec.phase == "decode" or max_query <= _FIA_DECODE_QUERY_LIMIT,
                causal=spec.causal, dtype=precision,
                l1_bytes=arch.l1_bytes, l0c_bytes=arch.l0c_bytes, ub_bytes=arch.ub_bytes,
                window=spec.window_size, sinks=sinks, antiquant=antiquant,
                sparse_mode=sparse_mode, full_mask=full_mask,
                rope_head_dim=rope_head_dim, min_q_seqlen=min_q_seqlen,
                batch_count=len(sequence_geometry),
            )
            s1, s2 = native.m_tile, native.s2_tile
            merge_group = native.merge_group
        elif antiquant and page and spec.head_dim == spec.v_head_dim == _FIA_GQA_WIDTH:
            # The PA antiquant host merges G and S1 only for single-query IFA.
            merge_group = max_query == 1
            s1 = _ANTIQUANT_GQA_M_TILE
            if not (paged and paged.s2_base_size):
                s2 = _ANTIQUANT_GQA_S2_TILE
        streams = spec.num_kv_heads if merge_group else spec.num_q_heads
        counts = ((shape, sum(1 for _ in run)) for shape, run in groupby(active)) if native else Counter(active).items()
        tiled = tuple((count, _tiles(spec, q, kv, page=page, s2=s2, s1=s1,
                                     reduction_quantum=reduction_quantum, merge_group=merge_group))
                      for (q, kv), count in counts)
        rectangles = sum(len(item.rectangle_commands) * count for count, item in tiled) * streams
        split_rows = partial_rows = critical_cells = 0
        if native is not None:
            owners = min(len(aics), native.used_cores)
            if native.fai_fd_plan is not None:
                owners, s2_depth, page_depth, split_rows, partial_rows, critical_cells = _fai_fd_depths(
                    active, native.fai_fd_plan,
                    num_q_heads=spec.num_q_heads, num_kv_heads=spec.num_kv_heads,
                    page=page, s2=s2,
                )
            elif native.fd_enabled:
                owners, s2_depth, page_depth, split_rows, partial_rows, critical_cells = _split_depths(
                    tiled, streams, owners, s2,
                )
            else:
                owners = min(owners, rectangles)
                s2_depth, page_depth, critical_cells = _command_depths(tiled, streams, owners)
        else:
            owners = min(len(aics), rectangles)
            s2_depth, page_depth, critical_cells = _command_depths(tiled, streams, owners)
        aics = aics[:owners]
        aiv_count = min(len(aivs), len(aics) * (arch.aiv_count // arch.aic_count))
        paired_aivs = tuple(aiv for aiv in aivs if aiv // 2 in aics)
        paired_mix = len(paired_aivs) == len(aics) * 2 and arch.has_l0c_to_ub
        aivs = paired_aivs if paired_mix else aivs[:aiv_count]
        long_prefill = (
            hw.soc_arch == "A5" and spec.phase == "prefill" and spec.kv_layout == "TND"
            and spec.causal and not spec.window_size and not (page or qfa or gather or antiquant)
            and max_query >= s1 and spec.head_dim == spec.v_head_dim == _FIA_GQA_WIDTH
            and precision in {"bf16", "fp16"} and paired_mix and arch.has_ub_to_l1
        )
        q_rows = spec.query_tokens * spec.num_q_heads
        q_operand_row = ceil(spec.head_dim * elem_bytes)
        q_payload = q_rows * q_operand_row
        query_scale = 0
        if qfa:
            scale_layout, scale_shape = qfa_query_scale(spec.query_tokens, spec.num_q_heads,
                                                       spec.num_kv_heads, spec.head_dim, max_query)
            if max_query and implementation != _QFA_IMPLEMENTATIONS[scale_layout]:
                raise ValueError(f"attention_qfa_abi_does_not_match_query_layout:{implementation}:{scale_layout}")
            query_scale = prod(scale_shape)
            for port in op.input_ports:
                if port.port_name in {"query_scale", "q_descale"} and (
                    port.storage_format != scale_layout or port.physical_shape != scale_shape
                ):
                    raise ValueError("attention_qfa_query_scale_layout_mismatch")
        elif precision == "mxfp4":
            query_scale = q_rows * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
        q_bytes = q_payload + query_scale
        kv_width = spec.num_kv_heads * (spec.head_dim + spec.v_head_dim)
        kv_elem = (
            1 if gather or qfa or mxfp8_kv or spec.kv_dtype in _FIA_MXFP8_CACHE
            else 0.5 if spec.kv_dtype == "mxfp4" else dtype_bytes(spec.kv_dtype)
        )
        kv_rows = sum(item.kv_rows * count for count, item in tiled) * (streams // spec.num_kv_heads)
        visible_rows = sum(item.unique_kv_rows * count for count, item in tiled)
        k_scale_row = spec.num_kv_heads * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
        v_scale_row = spec.num_kv_heads * spec.v_head_dim
        v_groups = sum(item.value_scale_groups * count for count, item in tiled)
        v_unique = sum(item.unique_value_scale_groups * count for count, item in tiled)
        key_scales = kv_rows * k_scale_row if qfa else 0
        value_scales = v_groups * v_scale_row if qfa else 0
        unique_key_scales = visible_rows * k_scale_row if qfa else 0
        unique_value_scales = v_unique * v_scale_row if qfa else 0
        if spec.kv_dtype == "mxfp4":
            value_scale_row = spec.num_kv_heads * _ceil_div(spec.v_head_dim, _QFA_SCALE_GROUP)
            key_scales = kv_rows * k_scale_row
            value_scales = kv_rows * value_scale_row
            unique_key_scales = visible_rows * k_scale_row
            unique_value_scales = visible_rows * value_scale_row
        k_aq_row = ceil(spec.head_dim * elem_bytes)
        v_aq_row = ceil(spec.v_head_dim * elem_bytes)
        if native_c8:
            key_binding, value_binding = spec.channel_quantization.value
            k_aq_row, v_aq_row = (
                ceil(prod(binding.parameter_shape) * dtype_bytes(binding.compute_dtype) / spec.num_kv_heads)
                for binding in (key_binding, value_binding)
            )
        if mxfp8_kv:
            # MXFP8 KV stores one E8M0 scale byte per 32 elements for every token row.
            k_mx_scale_row = spec.num_kv_heads * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
            v_mx_scale_row = spec.num_kv_heads * _ceil_div(spec.v_head_dim, _QFA_SCALE_GROUP)
            key_scales = kv_rows * k_mx_scale_row
            value_scales = kv_rows * v_mx_scale_row
            unique_key_scales = visible_rows * k_mx_scale_row
            unique_value_scales = visible_rows * v_mx_scale_row
            k_aq_row = k_mx_scale_row
            v_aq_row = v_mx_scale_row
        elif antiquant:
            # Each BN rectangle (or FD shard) loads its scales before traversing S2.
            scale_loads = max(rectangles, owners)
            key_scales = scale_loads * k_aq_row
            value_scales = scale_loads * v_aq_row
            unique_key_scales = min(owners, spec.num_kv_heads) * k_aq_row
            unique_value_scales = min(owners, spec.num_kv_heads) * v_aq_row
        table_bytes = sum(item.page_reads * count for count, item in tiled) * streams * _INDEX_BYTES
        unique_table = sum(item.unique_pages * count for count, item in tiled) * _INDEX_BYTES
        k_row_bytes = spec.num_kv_heads * ceil(spec.head_dim * kv_elem)
        v_row_bytes = spec.num_kv_heads * ceil(spec.v_head_dim * kv_elem)
        k_operand = kv_rows * k_row_bytes + key_scales
        v_operand = kv_rows * v_row_bytes + value_scales
        raw_kv = k_operand + v_operand
        unique_key = visible_rows * k_row_bytes + unique_key_scales
        unique_value = visible_rows * v_row_bytes + unique_value_scales
        unique_kv = min(raw_kv, unique_key + unique_value)
        # Sibling heads read the same index vector concurrently. Its reuse
        # distance is one live tile per owner, not the whole KV cache.
        live_rows = min(kv_rows, s2 * _S2_PIPELINE_SLOTS)
        index_window = unique_table + live_rows * owners * ceil((spec.head_dim + spec.v_head_dim) * kv_elem)
        table_hits = max(0, table_bytes - unique_table) if index_window <= l2_capacity else 0
        # BN traverses the sibling Q heads of each KV head together. A full
        # group on adjacent owners can reuse each page before advancing S2,
        # even when retaining every page for the invocation would exceed L2.
        group = spec.num_q_heads // spec.num_kv_heads
        peers = min(len(active) * spec.num_kv_heads, owners // group)
        tile_working_set = s2 * peers * ceil((spec.head_dim + spec.v_head_dim) * kv_elem) * _S2_PIPELINE_SLOTS
        peer_reuse = (not merge_group and bool(owners) and owners % group == 0
                      and len(set(active)) == 1
                      and all(len(item.rectangle_commands) == 1 for _, item in tiled)
                      and tile_working_set + unique_table <= l2_capacity)
        reuse = peer_reuse or unique_kv + unique_table <= l2_capacity
        score = sum(item.fixpipe_score_bytes * count for count, item in tiled)
        partial = sum(item.fixpipe_output_bytes * count for count, item in tiled)
        pairs = sum(item.issued_pairs * count for count, item in tiled)
        useful = sum(item.useful_pairs * count for count, item in tiled)
        row_visits = sum(item.probability_rows * count for count, item in tiled)
        qk_cells = sum(item.qk_cube_cells * count for count, item in tiled)
        pv_cells = sum(item.pv_cube_cells * count for count, item in tiled)
        pv_accumulator_rows = sum(item.pv_accumulator_rows * count for count, item in tiled)
        load_setup_ms = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / 1e6
        fixpipe_setup_ms = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0)) / 1e6
        intra_block = (hw.soc_arch == "A5" and paired_mix and hw.dispatch_envelope.present
                       and hw.dispatch_envelope.value.mode4_supported)
        sync_band = "mode4_intra_block_ns" if intra_block else "mode2_paired_ns"
        paired_sync_ms = hw.primitive_band("P13_crosscore_sync", sync_band).value_or(0.0) / 1e6
        fixpipe_in = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic").value_or(0.0)
        fixpipe_out = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value_or(0.0)
        out_bytes = int(q_rows * spec.v_head_dim * dtype_bytes(spec.output_dtype))
        lse_bytes = q_rows * _FP32_BYTES if spec.return_lse else 0
        stages: list[LeafStageSpec] = []
        copy_hit_bps = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core").value_or(0.0)
        inputs = op.input_ports
        query_port = _operand_port(inputs, "query", "q")
        key_port = _operand_port(inputs, "key", "k", "key_cache")
        value_port = _operand_port(inputs, "value", "v", "value_cache")
        key_scale_port = _operand_port(inputs, "key_scale", "k_descale", "key_antiquant_scale")
        value_scale_port = _operand_port(inputs, "value_scale", "v_descale", "value_antiquant_scale")
        kv_port = _operand_port(inputs, "kv", "kv_cache")
        table_port = _operand_port(inputs, "block_table", "blocktable", "blockTable")
        output_port = _operand_port(op.output_ports, "output", "out", "attention_out", "attn_out")
        lse_port = _operand_port(op.output_ports, "lse", "softmax_lse", "softmax_lse_out")

        def placements(*uses: tuple[PipeName, tuple[int, ...]]) -> tuple[PipePlacement, ...]:
            return tuple(PipePlacement(pipe, units) for pipe, units in uses if units)

        def compute(
            name: str, *, cube: int = 0, vector: int = 0, latency_ms: float = 0,
            caps: tuple[PipeCapTerm, ...] = (), mte1_bytes: float = 0, fixpipe_bytes: float = 0,
            mte3_bytes: float = 0, hccl_bytes: float = 0,
            aiv_units: tuple[int, ...] | None = None,
        ) -> None:
            vec_units = aivs if aiv_units is None else aiv_units
            placement = placements(
                *((("aic", aics),) if cube else ()),
                *((("aiv", vec_units),) if vector else ()),
                *((("mte1", aics),) if mte1_bytes else ()),
                *((("fixpipe", aics),) if fixpipe_bytes else ()),
                *((("mte3", vec_units),) if mte3_bytes else ()),
            )
            stages.append(LeafStageSpec(name, ResourceWorkTerms(
                aic_flops=((precision, cube),) if cube else (), aiv_ops=vector,
                aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
                mte1_bytes=mte1_bytes, fixpipe_bytes=fixpipe_bytes, mte3_bytes=mte3_bytes, hccl_bytes=hccl_bytes,
            ), latency_ms=latency_ms, placement=placement, caps=caps))

        def memory(name: str, size: int, *, write: bool = False, hit: int = 0,
                   vector: bool = False, fixpipe: bool = False, latency_ms: float = 0,
                   caps: tuple[PipeCapTerm, ...] = (), local_hits: bool = False,
                   operand_port: Slot[PortName] = EMPTY_SLOT,
                   parts: tuple[tuple[int, int, Slot[PortName]], ...] = (),
                   aiv_units: tuple[int, ...] | None = None) -> None:
            if not size:
                return
            pipe: PipeName = "fixpipe" if fixpipe else "mte3" if write else "mte2_aiv" if vector else "mte2_aic"
            amounts = tuple(
                (logical, _align(logical, sector), _align(logical - hits, sector), port)
                for logical, hits, port in parts or ((size, hit, operand_port),) if logical
            )
            vec_units = aivs if aiv_units is None else aiv_units
            lanes = vec_units if pipe in {"mte2_aiv", "mte3"} else aics
            # The native paged host already partitions copy work by its tiling.
            # For the analytic schedule an issued sector occupies one copy lane.
            if native is None and aiv_units is None:
                lanes = lanes[:sum(aligned // sector for _, aligned, _, _ in amounts)]
            if local_hits and pipe == "mte2_aic" and copy_hit_bps > 0 and any(
                aligned > miss for _, aligned, miss, _ in amounts
            ):
                caps += (PipeCapTerm(pipe, copy_hit_bps * len(lanes) / _MS_PER_SECOND),)
            copy_hits = local_hits and pipe in {"mte2_aic", "fixpipe"} and any(
                cap.pipe == pipe for cap in caps
            )
            accesses = tuple(
                DirectionalHbmAccess(die, "write" if write else "read", logical, aligned, aligned - miss,
                                     miss, sector, miss, pipe, l2_hits_on_copy_pipe=copy_hits and aligned > miss,
                                     operand_port=port)
                for logical, aligned, miss, port in amounts
            )
            miss = sum(access.miss_bytes for access in accesses)
            stages.append(LeafStageSpec(name, ResourceWorkTerms(
                hbm_read_bytes=0 if write else miss, hbm_write_bytes=miss if write else 0,
            ), latency_ms=latency_ms, placement=placements((pipe, lanes)),
                hbm_accesses=accesses, caps=caps))

        def scaled_parts(
            size: int, hit: int, scales: int, unique_scales: int,
            payload_port: Slot[PortName], scale_port: Slot[PortName],
        ) -> tuple[tuple[int, int, Slot[PortName]], ...]:
            if not scale_port.present:
                return ((size, hit, payload_port),)
            payload = size - scales
            scale_hits = min(hit, max(hit - payload, scales - unique_scales, 0))
            return ((payload, hit - scale_hits, payload_port), (scales, scale_hits, scale_port))

        handoff_sync_indices: set[int] = set()

        def handoff(name: str, size: int, input_bytes: int, via_gm: bool, read_name: str, *, cached: bool) -> None:
            if not size:
                return
            delivered = _align(size, sector) if via_gm else size
            nominal = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(bound_active_units) if (bound_active_units := len(aics)) is not None else Slot())
            output_bps = min(nominal, fixpipe_out * len(aics)) if fixpipe_out else nominal
            input_bps = fixpipe_in * len(aics) if fixpipe_in else 2 * output_bps
            caps = (PipeCapTerm("fixpipe", fixpipe_transfer_rate(input_bytes, delivered, input_bps, output_bps)
                                / 1000),)
            setup = s2_depth * fixpipe_setup_ms
            if via_gm:
                memory(name, size, write=True, hit=size if cached else 0,
                       fixpipe=True, latency_ms=setup, caps=caps, local_hits=arch22_prefill)
            else:
                compute(name, fixpipe_bytes=size, latency_ms=setup, caps=caps)
            # GM publication needs the forward flag. A direct UB slot also needs its release flag.
            sync_ms = s2_depth * paired_sync_ms * (0.5 if via_gm else 1)
            if sync_ms:
                compute(f"{name}_sync", latency_ms=sync_ms)
                handoff_sync_indices.add(len(stages) - 1)
            if via_gm:
                memory(read_name, size, vector=True, hit=size if cached else 0)

        decode_schedule = decode_schedule and bool(aivs)
        barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / 1e6
        if decode_schedule:
            cycle_ms = _MS_PER_SECOND / arch.clock_hz
            scalar_load_ms = _FIA_COLD_DESCRIPTOR_CYCLES * cycle_ms
            descriptor_reads = _FIA_SEQUENCE_DESCRIPTOR_READS * _ceil_div(len(active) * streams, owners)
            compute("fia_batch_schedule", vector=descriptor_reads * len(aivs),
                    latency_ms=descriptor_reads * scalar_load_ms + barrier_ms)
            flag_ms = paired_sync_ms if intra_block else (
                hw.primitive_band("P13_crosscore_sync", "cv_flag_handshake_ns").value_or(paired_sync_ms * 1e6) / 1e6
            )
            # Fill and drain touch cold descriptors and wait for slot publication.
            # Arch22 also releases the slots through GM before their first reuse.
            prime = _FIA_CV_TRANSITIONS * (_FIA_PREFILL_PRELOAD_SLOTS + _S2_PIPELINE_SLOTS)
            gm_workspace = not (paired_mix and arch.has_ub_to_l1)
            cv_fill_ms = prime * (scalar_load_ms + flag_ms)
            if gm_workspace:
                cv_fill_ms += prime * flag_ms + barrier_ms
            control_ops = _FIA_CV_TRANSITIONS * s2_depth + page_depth
            # FFTS advances the ping-pong ring while the next page is fetched.
            cv_steady_ms = s2_depth * flag_ms * (_FIA_CV_TRANSITIONS if intra_block else 1) + (
                control_ops * _FIA_PAGE_INDEX_CYCLES * cycle_ms
            )
            paired_sync_ms = 0.0
        stage1_kv_bytes = raw_kv
        if gather and kv_rows:
            blocks_per_sequence = paged.block_table_cols if paged is not None else 0
            blocks_per_sequence = blocks_per_sequence or max(_ceil_div(kv, page) for _, kv in active)
            nz_bytes = len(active) * blocks_per_sequence * page * kv_width
            dense_rows = sum(kv for _, kv in active)
            dense_bytes = dense_rows * kv_width * 2
            memory("gather_block_table", len(active) * blocks_per_sequence * _INDEX_BYTES,
                   vector=True, operand_port=table_port)
            key_bytes = len(active) * blocks_per_sequence * page * spec.num_kv_heads * spec.head_dim
            memory("gather_int8_nz", nz_bytes, vector=True, operand_port=kv_port,
                   parts=((key_bytes, 0, key_port), (nz_bytes - key_bytes, 0, value_port))
                   if key_port.present or value_port.present else ())
            key_scale_bytes = spec.num_kv_heads * spec.head_dim * 2
            memory("antiquant_scales", kv_width * 2, vector=True,
                   operand_port=_operand_port(inputs, "antiquant_scale", "kv_scale"),
                   parts=((key_scale_bytes, 0, key_scale_port), (kv_width * 2 - key_scale_bytes, 0, value_scale_port))
                   if key_scale_port.present or value_scale_port.present else ())
            compute("gather_dequant_bf16", vector=dense_rows * kv_width)
            memory("dense_kv_materialize", dense_bytes, write=True)
            dense_read = kv_rows * kv_width * 2
            stage1_kv_bytes = dense_read
            memory("dense_kv_read", dense_read, hit=dense_read if dense_bytes <= l2_capacity else 0,
                   latency_ms=2 * s2_depth * load_setup_ms)
            k_operand = kv_rows * spec.num_kv_heads * spec.head_dim * 2
            v_operand = dense_read - k_operand
        elif antiquant or native is not None:
            memory("block_table", table_bytes, vector=antiquant, operand_port=table_port,
                   hit=table_hits)
        else:
            working_set = unique_kv + unique_table
            reuse = working_set <= l2_capacity
            memory("block_table", table_bytes, vector=True, operand_port=table_port,
                   hit=table_hits)
            kv_hits_total = raw_kv - unique_kv if reuse else 0
            key_hits = min(kv_hits_total, max(0, kv_hits_total - v_operand, k_operand - unique_key))
            kv_parts: tuple[tuple[int, int, Slot[PortName]], ...] = ()
            if any(port.present for port in (key_port, value_port, key_scale_port, value_scale_port)):
                kv_parts = (
                    *scaled_parts(k_operand, key_hits, key_scales, unique_key_scales, key_port, key_scale_port),
                    *scaled_parts(v_operand, kv_hits_total - key_hits, value_scales, unique_value_scales,
                                  value_port, value_scale_port),
                )
            memory("kv_payload_and_scales", raw_kv, hit=kv_hits_total, operand_port=kv_port,
                   parts=kv_parts,
                   latency_ms=2 * (page_depth if page else s2_depth) * load_setup_ms, local_hits=arch22_prefill)
        kv_load = stages.pop() if kv_rows and not (antiquant or native is not None) else None
        for port in op.input_ports:
            if query_port.present and port.port_name == query_port.value.value and port.onchip_ub_resident:
                q_bytes = 0
        query_scale_port = _operand_port(inputs, "query_scale", "q_descale")
        reload_q = split_rows * q_operand_row if q_bytes else 0
        reload_hits = reload_q if q_bytes <= l2_capacity else 0
        memory("query", q_bytes + reload_q, hit=reload_hits, operand_port=query_port,
               parts=((q_payload + reload_q, reload_hits, query_port), (query_scale, 0, query_scale_port))
               if query_scale_port.present else ())
        for port in op.input_ports:
            if port.port_name in {"attention_mask", "atten_mask"} and spec.causal and (not qfa or max_query > 1):
                memory("attention_mask", port.physical_bytes, vector=True, operand_port=Slot.of(PortName(port.port_name)))
        s2_start = len(stages)
        phased_kv = antiquant or native is not None
        command_setup_ms = (page_depth if page else s2_depth) * load_setup_ms
        if page and hw.soc_arch != "A5":
            # Arch22 serializes the block-table command ahead of each operand DMA.
            command_setup_ms += page_depth * fixpipe_setup_ms

        def kv_caps(width: int, port: Slot[PortName]) -> tuple[PipeCapTerm, ...]:
            layout = (next((physical.affine_view for contract, physical in zip(inputs, op.inputs, strict=True)
                            if contract.port_name == port.value.value), EMPTY_SLOT) if port.present else EMPTY_SLOT)
            row_bytes = ceil(width * kv_elem)
            # PA_BNBD/PA_NZ/BNSD store adjacent rows from the same head.
            # PA_BSND/PA_BBND interleave KV heads within each token stride.
            pitch = row_bytes if spec.kv_layout in {"PA_BNBD", "PA_NZ", "BNSD"} else row_bytes * spec.num_kv_heads
            stride = pitch
            if layout.present:
                view = layout.value
                if view.strides_bits and view.strides_bits[-1] != view.elem_bits:
                    row_bytes = ceil(view.elem_bits / 8)
                    stride = ceil(abs(view.strides_bits[-1]) / 8)
                elif view.strides_bits and spec.kv_layout != "PA_NZ":
                    sequence_axis = (
                        _PA_BSND_SEQUENCE_AXIS if len(view.shape) >= abs(_PA_BSND_SEQUENCE_AXIS)
                        and view.shape[-2] == spec.num_kv_heads and spec.kv_layout != "PA_BNBD" else -2
                    )
                    if len(view.strides_bits) >= -sequence_axis:
                        stride = ceil(abs(view.strides_bits[sequence_axis]) / 8)
            stripe = row_bytes
            full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
            observed = _strided_kv_rate(hw, stripe, stride) if stride > stripe else None
            rate = min(full_rate, observed) if observed is not None else full_rate
            if stride > stripe and observed is None:
                burst = arch.hbm_burst_granule_bytes
                rate *= stripe / _align(stripe, burst)
            if antiquant and page:
                gather_bw = hw.gather_cold_bw(stripe)
                if gather_bw.found:
                    rate = min(rate, gather_bw.value)
            cold = hw.cold_aic_hbm_bw(owners)
            if cold.found:
                rate = min(rate, cold.value)
            else:
                rate = min(rate, arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(owners)))
            caps_out: tuple[PipeCapTerm, ...] = (PipeCapTerm("hbm_r", rate / _MS_PER_SECOND),)
            if antiquant:
                aiv_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0)
                if aiv_rate:
                    caps_out += (PipeCapTerm("mte2_aiv", aiv_rate * len(aivs) / _MS_PER_SECOND),)
            return caps_out

        def kv_hits(size: int, row_bytes: int, scales: int, scale_row_bytes: int) -> int:
            if not reuse:
                return 0
            visits = size - visible_rows * row_bytes - scales
            if antiquant:
                # Per-channel scales stay in the producer UB across S2 for
                # each BN rectangle. Other rectangles can still hit L2.
                visits += scales - min(scales, spec.num_kv_heads * scale_row_bytes)
            return max(0, visits)

        score_tiles = frozenset(tile for _, item in tiled for tile in item.score_tiles)
        state_rows = max((m for m, _ in score_tiles), default=0)
        # An Arch35 MIX block assigns half of M to each AIV. This is
        # AscendC vector code and does not reserve the SIMT scratch area.
        aiv_split = 2 if paired_mix else 1
        state_bytes = _ceil_div(state_rows, aiv_split) * (spec.v_head_dim + _ONLINE_STATE_SCALARS) * _FP32_BYTES
        ub_available = arch.ub_bytes - state_bytes
        flag_mte2_v_ms = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0) / _NS_PER_MS
        flag_v_mte3_ms = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0) / _NS_PER_MS
        pipe_v_ms = (
            hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)
            or hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
        ) / _NS_PER_MS
        # The AIV publishes each expanded operand into the shared L1 slot and
        # reacquires that slot only after Cube consumes the preceding operand.
        antiquant_sync_ms = s2_depth * paired_sync_ms
        antiquant_via_gm = native_c8 and not arch.has_ub_to_l1
        antiquant_workspace_in_l2 = (
            len(aics) * s2 * (spec.head_dim + spec.v_head_dim) * elem_bytes * _S2_PIPELINE_SLOTS <= l2_capacity
        )
        antiquant_ub_peak = 0
        antiquant_barrier_total_ms = 0.0
        mx_scale_total_pages = sum(item.page_reads * count for count, item in tiled) * streams
        mx_scale_unique_pages = sum(item.unique_pages * count for count, item in tiled) * spec.num_kv_heads

        def mx_scale_load(
            name: str, logical_bytes: int, unique_bytes: int, width: int, scale_port: Slot[PortName],
        ) -> int:
            if not logical_bytes:
                return 0
            scale_burst = max(sector, _MX_KV_SCALE_BURST_BYTES)
            page_scale_bytes = (
                page * _ceil_div(width, _QFA_SCALE_GROUP)
                if page > 0 else _ceil_div(width, _QFA_SCALE_GROUP)
            )
            if page > 0:
                per_page_burst = _align(page_scale_bytes, scale_burst)
                aligned = max(_align(logical_bytes, scale_burst), mx_scale_total_pages * per_page_burst)
                miss = (
                    max(_align(unique_bytes, scale_burst), mx_scale_unique_pages * per_page_burst)
                    if reuse else aligned
                )
            else:
                aligned = _align(logical_bytes, scale_burst)
                miss = _align(unique_bytes, scale_burst) if reuse else aligned
            miss = min(aligned, miss)
            hit = aligned - miss
            full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
            gather_stripe = min(page_scale_bytes, scale_burst) if page > 0 else _ceil_div(width, _QFA_SCALE_GROUP)
            gather_bw = hw.gather_cold_bw(max(1, gather_stripe))
            rate = min(full_rate, gather_bw.value) if gather_bw.found else full_rate
            cold = hw.cold_aic_hbm_bw(owners)
            if cold.found:
                rate = min(rate, cold.value)
            else:
                rate = min(rate, arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(owners)))
            scale_caps: tuple[PipeCapTerm, ...] = (PipeCapTerm("hbm_r", rate / _MS_PER_SECOND),)
            aiv_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0)
            if aiv_rate:
                scale_caps += (PipeCapTerm("mte2_aiv", aiv_rate * len(aivs) / _MS_PER_SECOND),)
            access = DirectionalHbmAccess(
                die, "read", logical_bytes, aligned, hit, miss, scale_burst, miss, "mte2_aiv",
                operand_port=scale_port,
            )
            stages.append(LeafStageSpec(
                name, ResourceWorkTerms(hbm_read_bytes=miss), latency_ms=command_setup_ms,
                placement=placements(("mte2_aiv", aivs)), hbm_accesses=(access,), caps=scale_caps,
            ))
            return miss

        def antiquant_operand(name: str, width: int) -> int:
            nonlocal antiquant_ub_peak, antiquant_barrier_total_ms
            elements = kv_rows * spec.num_kv_heads * width
            expanded_bytes = ceil(elements * elem_bytes)
            s2_per_aiv = _ceil_div(s2, aiv_split)
            scale_ub_per_row = _ceil_div(width, _QFA_SCALE_GROUP) * (1 + ceil(elem_bytes)) if mxfp8_kv else 0
            per_row_ub = ceil(width * (kv_elem + elem_bytes)) + scale_ub_per_row
            ub_budget = max(per_row_ub, (ub_available // 2) if ub_available > 0 else (arch.ub_bytes // 2))
            raw_split = max(1, min(s2_per_aiv, ub_budget // max(1, per_row_ub)))
            copy_split_s = (
                max(1, (raw_split // _CUBE_FRACTAL) * _CUBE_FRACTAL)
                if raw_split >= _CUBE_FRACTAL else raw_split
            )
            copy_loops = _ceil_div(s2_per_aiv, copy_split_s)
            stage_ub = copy_split_s * per_row_ub + (0 if mxfp8_kv else ceil(width * elem_bytes))
            antiquant_ub_peak = max(antiquant_ub_peak, stage_ub)
            if fp8_kv:
                scale_expand_ops = (
                    _ARCH35_E8M0_EXPAND_OPS * _ceil_div(elements, _QFA_SCALE_GROUP)
                    if mxfp8_kv else 0
                )
                dequant_ops = _ARCH35_FP8_ANTIQUANT_OPS * elements + scale_expand_ops
                per_s2_barrier_ms = (
                    copy_loops * (flag_mte2_v_ms + pipe_v_ms + flag_v_mte3_ms)
                    + ((flag_mte2_v_ms + pipe_v_ms) if mxfp8_kv else 0.0)
                )
            else:
                # Arch35 W8 NZ casts through FP16 for BF16 queries. Arch22
                # DequantKV widens to FP32 for scale multiplication, then narrows.
                casts = _ARCH22_INT8_ANTIQUANT_CASTS if antiquant_via_gm else 1 + (native_c8 and precision == "bf16")
                dequant_ops = (casts + 1) * elements
                per_s2_barrier_ms = copy_loops * (flag_mte2_v_ms + flag_v_mte3_ms) if not antiquant_via_gm else 0.0
            barrier_stage_ms = s2_depth * per_s2_barrier_ms
            antiquant_barrier_total_ms += barrier_stage_ms
            compute(f"{name}_antiquant", vector=dequant_ops,
                    mte3_bytes=0 if antiquant_via_gm else expanded_bytes,
                    latency_ms=antiquant_sync_ms + barrier_stage_ms)
            if antiquant_via_gm:
                hits = expanded_bytes if antiquant_workspace_in_l2 else 0
                memory(f"{name}_antiquant_workspace_write", expanded_bytes, write=True, hit=hits)
                memory(f"{name}_antiquant_workspace_read", expanded_bytes, hit=hits)
            return expanded_bytes

        k_mx_scale_miss = v_mx_scale_miss = 0
        if phased_kv:
            if mxfp8_kv:
                k_payload_bytes = kv_rows * k_row_bytes
                k_payload_hits = max(0, k_payload_bytes - visible_rows * k_row_bytes) if reuse else 0
                memory("key_load", k_payload_bytes, vector=True, hit=k_payload_hits,
                       latency_ms=command_setup_ms,
                       operand_port=key_port if key_port.present else kv_port,
                       caps=kv_caps(spec.head_dim, key_port if key_port.present else kv_port))
                k_mx_scale_miss = mx_scale_load(
                    "key_scale_load", key_scales, unique_key_scales, spec.head_dim, key_scale_port,
                )
            else:
                key_hits = kv_hits(k_operand, k_row_bytes, key_scales, k_aq_row)
                memory("key_load", k_operand, vector=antiquant, latency_ms=command_setup_ms,
                       parts=scaled_parts(k_operand, key_hits, key_scales,
                                          unique_key_scales if antiquant else key_scales,
                                          key_port if key_port.present else kv_port, key_scale_port),
                       caps=kv_caps(spec.head_dim, key_port if key_port.present else kv_port))
            if antiquant:
                k_operand = antiquant_operand("key", spec.head_dim)
        if kv_load is not None:
            read_caps = (*kv_caps(spec.head_dim, key_port if key_port.present else kv_port),
                         *kv_caps(spec.v_head_dim, value_port if value_port.present else kv_port))
            if read_caps:
                read_cap = replace(read_caps[0], max_rate=min(cap.max_rate for cap in read_caps))
                kv_load = replace(kv_load, caps=(*kv_load.caps, read_cap))
            stages.append(kv_load)
        compute("qk", cube=2 * qk_cells * _align(spec.head_dim, reduction_quantum),
                mte1_bytes=row_visits * q_operand_row + k_operand)

        def direct_ub(m: int, n: int) -> bool:
            return gqa_l0c_to_ub_legal(
                tile_m=_ceil_div(m, aiv_split), tile_n=n, output_bits=_FP32_BITS, available_ub_bytes=ub_available,
                split_k=1, paired_mix=paired_mix, inline_gm_post_ops=0,
            )

        # Fixpipe can publish a tail into a padded UB slot while softmax masks the unused lanes.
        score_via_gm = not all(direct_ub(m, _align(n, _SCORE_UB_ALIGN)) for m, n in score_tiles)
        v_width = _align(spec.v_head_dim, _CUBE_FRACTAL)
        pv_via_gm = spec.v_head_dim > _FIA_GQA_WIDTH or not all(direct_ub(m, v_width) for m, _ in score_tiles)
        probability_via_gm = not arch.has_ub_to_l1
        probability = ceil(pairs * elem_bytes)
        if qfa:
            # One E8M0 factor per 32 probability columns, padded in pairs.
            probability += sum(count * rows * 2 * _ceil_div(cells // rows, 2 * _QFA_SCALE_GROUP)
                               for count, item in tiled for _, _, rows, cells in item.rectangle_commands) * streams
        if arch22_prefill:
            # Score, probability and PV occupy separate slots in the GM ring.
            workspace_total_bytes = (
                owners * s1 * ((s2 + v_width) * _FP32_BYTES + ceil(s2 * elem_bytes)) * _S2_PIPELINE_SLOTS
            )
        elif native is not None and native.fai_fd_plan is not None:
            # Arch22 FAInferTiling reserves 3 preload slots of 128x512 for mm1/sm/mm2/update.
            workspace_total_bytes = (
                owners
                * _ARCH22_FAI_WS_BLOCK_ELEMS
                * (_ARCH22_FAI_WS_FP32_SLOTS * _FP32_BYTES + ceil(elem_bytes))
                * _FIA_PREFILL_PRELOAD_SLOTS
            )
        elif hw.soc_arch in {"A2", "A3"}:
            # Arch22 FiaTilingNonQuant::CalcNormalWorkspaceSize reserves 3 preload slots
            # of mm1 (FP32 + elem) and mm2+v2 (2*FP32) over the 512x512 workspace grid.
            mm1_elems = max(s1 * s2, _ARCH22_FIA_PREFILL_GROUP_ROWS * _ARCH22_FIA_PREFILL_GROUP_ROWS)
            mm2_rows = max(s1, _ARCH22_FIA_PREFILL_GROUP_ROWS) if fia_layout in {"TND", "NTD"} else max(s1, _FIA_TILE)
            workspace_total_bytes = (
                owners
                * (mm1_elems * (_FP32_BYTES + ceil(elem_bytes)) + mm2_rows * v_width * _ARCH22_GM_MM2_BUFFERS * _FP32_BYTES)
                * _FIA_PREFILL_PRELOAD_SLOTS
            )
        else:
            workspace_total_bytes = arch.aic_count * max(s1, _FIA_TILE) * max(s2, v_width) * _FP32_BYTES * _S2_PIPELINE_SLOTS
        workspace_fits_l2 = l2_capacity > 0 and workspace_total_bytes <= l2_capacity
        handoff("score_fixpipe", score, qk_cells * _FP32_BYTES, score_via_gm, "score_workspace_read",
                cached=workspace_fits_l2)
        compute("online_softmax", vector=5 * pairs + 4 * row_visits)
        if probability_via_gm:
            memory("probability_workspace_write", probability, write=True,
                   hit=probability if workspace_fits_l2 else 0)
            memory("probability_workspace_read", probability, hit=probability if workspace_fits_l2 else 0,
                   local_hits=arch22_prefill)
        else:
            compute("probability_to_l1", mte3_bytes=probability)
        if phased_kv:
            if mxfp8_kv:
                v_payload_bytes = kv_rows * v_row_bytes
                v_payload_hits = max(0, v_payload_bytes - visible_rows * v_row_bytes) if reuse else 0
                memory("value_load", v_payload_bytes, vector=True, hit=v_payload_hits,
                       latency_ms=command_setup_ms,
                       operand_port=value_port if value_port.present else kv_port,
                       caps=kv_caps(spec.v_head_dim, value_port if value_port.present else kv_port))
                v_mx_scale_miss = mx_scale_load(
                    "value_scale_load", value_scales, unique_value_scales, spec.v_head_dim, value_scale_port,
                )
            else:
                value_hits = kv_hits(v_operand, v_row_bytes, value_scales, v_aq_row)
                memory("value_load", v_operand, vector=antiquant, latency_ms=command_setup_ms,
                       parts=scaled_parts(v_operand, value_hits, value_scales,
                                          unique_value_scales if antiquant else value_scales,
                                          value_port if value_port.present else kv_port, value_scale_port),
                       caps=kv_caps(spec.v_head_dim, value_port if value_port.present else kv_port))
            if antiquant:
                v_operand = antiquant_operand("value", spec.v_head_dim)
        if mxfp8_kv:
            stage1_kv_bytes = kv_rows * (k_row_bytes + v_row_bytes) + k_mx_scale_miss + v_mx_scale_miss
        compute("pv", cube=2 * pv_cells * v_width, mte1_bytes=probability + v_operand)
        handoff("pv_fixpipe", partial, pv_accumulator_rows * v_width * _FP32_BYTES,
                pv_via_gm, "partial_workspace_read", cached=workspace_fits_l2)
        if phased_kv or long_prefill or arch22_prefill:
            compute("online_output", vector=2 * spec.v_head_dim * row_visits)
        s2_end = len(stages)
        compute("normalize", vector=spec.v_head_dim * (
            q_rows + split_rows + (0 if phased_kv or long_prefill or arch22_prefill else 2 * row_visits)
        ))
        partial_bytes = 0
        if partial_rows:
            if native is not None and native.fai_fd_plan is not None:
                # Arch22 FAInferTiling stores FP32 splitLse (4B) + FP32 splitO (Dv*4B)
                # only for actually-split rows (totalSplitNodeNum > 0).
                partial_bytes = partial_rows * (spec.v_head_dim * _FP32_BYTES + _FP32_BYTES)
            else:
                # Only split M rectangles publish FD state. Both Arch22 and Arch35
                # store max and sum in two 32-byte aligned slots per participating row.
                state_per_row = 2 * _CUBE_OPERAND_ROW_BYTES
                partial_bytes = partial_rows * (v_width * _FP32_BYTES + state_per_row)
            fd_used_vec = (
                native.fd_used_vec_num if (native is not None and native.fd_used_vec_num > 0)
                else min(len(aivs), max(1, rectangles))
            )
            fd_aivs = aivs[:min(len(aivs), max(1, fd_used_vec))]
            partials_resident = l2_capacity > 0 and (stage1_kv_bytes + partial_bytes) <= l2_capacity
            partial_hits = partial_bytes if partials_resident else 0
            fd_read_caps: tuple[PipeCapTerm, ...] = ()
            if not partials_resident:
                fd_cores = max(1, _ceil_div(len(fd_aivs), max(1, arch.aiv_count // arch.aic_count)))
                full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
                cold_fd = hw.cold_aic_hbm_bw(fd_cores)
                fd_hbm_r = min(full_rate, cold_fd.value) if cold_fd.found else min(
                    full_rate, arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(len(fd_aivs))),
                )
                fd_read_caps = (PipeCapTerm("hbm_r", fd_hbm_r / _MS_PER_SECOND),)
            memory("flashdecode_partials_write", partial_bytes, write=True, hit=partial_hits)
            compute("flashdecode_sync", latency_ms=barrier_ms)
            memory("flashdecode_partials_read", partial_bytes, vector=True,
                   hit=partial_hits, caps=fd_read_caps, aiv_units=fd_aivs)
            compute("flashdecode_merge", vector=partial_rows * (2 * spec.v_head_dim + _SPLIT_MERGE_SCALAR_OPS),
                    aiv_units=fd_aivs)
        memory("output", out_bytes + lse_bytes, write=True,
               parts=((out_bytes, 0, output_port), (lse_bytes, 0, lse_port)))
        link_us = 0.0
        ports = op.output_ports or (TensorPortContract(
            "output", "TND", parse_dtype_code(spec.output_dtype),
            (spec.query_tokens, spec.num_q_heads, spec.v_head_dim),
            (spec.query_tokens, spec.num_q_heads, spec.v_head_dim), out_bytes, out_bytes,
        ),)
        if spec.return_lse and not lse_port.present:
            shape = (spec.query_tokens, spec.num_q_heads)
            ports += (TensorPortContract("lse", "ND", DTypeCode.FP32, shape, shape, lse_bytes, lse_bytes),)
        edges = [SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)]
        if decode_schedule:
            if antiquant:
                cv_steady_ms += 2 * s2_depth * flag_ms + antiquant_barrier_total_ms
            # The controller and stream join at normalization. A deep legacy
            # S1 itinerary uses the same double-buffered service as FlashDecode.
            compute("fia_cv_schedule", vector=(prime + control_ops) * len(aivs),
                    latency_ms=max(cv_fill_ms, cv_steady_ms))
            cv_edges = (SyncEdge("fia_batch_schedule", "fia_cv_schedule", "control"),
                        SyncEdge("fia_cv_schedule", "normalize", "control"))
        waves: tuple[TileWaveSpec, ...] = ()
        stage_links = any(wait.wait_stage for wait in stream.wait_events) or any(
            signal.signal_stage for signal in stream.signal_events)
        total = None
        if ((arch22_prefill or (long_prefill and not (score_via_gm or pv_via_gm))) and not stage_links
                and s2_depth > 2 * (_FIA_PREFILL_PRELOAD_SLOTS - 1)):
            total = _total(stages, precision)
            stages[s2_start:s2_end] = _prefill_s2_pipeline(
                stages[s2_start:s2_end], s2_depth, precision, critical_cells=critical_cells, tile_cells=s1 * s2,
                sync_indices=frozenset(idx - s2_start for idx in handoff_sync_indices if s2_start <= idx < s2_end),
            )
            edges = [SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)]
        elif decode_schedule and s2_depth >= _S2_PIPELINE_SLOTS and not stage_links:
            total = _total(stages, precision)
            body = stages[s2_start:s2_end]
            work = _total(body, precision)
            # The two slots overlap K/V DMA and Cube/Vector service. Sum
            # commands on each pipe and expose one slot's setup at the head.
            stages[s2_start:s2_end] = [LeafStageSpec(
                "s2_decode_stream", replace(work, l2_bytes=0),
                hbm_accesses=tuple(access for stage in body for access in stage.hbm_accesses),
                placement=tuple({place: None for stage in body for place in stage.placement}),
                caps=_s2_stream_caps(body),
                latency_ms=sum(stage.latency_ms for stage in body) / s2_depth,
            )]
            edges = [SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages[:-1])]
        elif ((legacy_s1 or (antiquant and not merge_group)) and s2_depth >= _S2_PIPELINE_SLOTS
              and not stage_links):
            body = stages[s2_start:s2_end]
            loop_edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(body))
            loop_edges += tuple(SyncEdge(stage.stage_id, stage.stage_id, "loop_lag", iteration_lag=1)
                                for stage in body)
            prefix, suffix = stages[:s2_start], stages[s2_end:]
            phases = (
                WavePhaseSpec("inputs", tuple(prefix),
                              tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(prefix))),
                WavePhaseSpec("s2_tiles", tuple(_s2_batch(s, 0, 1, s2_depth, periodic=True) for s in body),
                              loop_edges, repeat_count=s2_depth - 1),
                WavePhaseSpec("s2_tail", tuple(
                    _s2_batch(s, s2_depth - 1, s2_depth, s2_depth, periodic=True) for s in body),
                    loop_edges),
            )
            drain = WavePhaseSpec("output", tuple(suffix),
                                  tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(suffix)),
                                  is_drain=True)
            waves = (TileWaveSpec(0, (0,), phases, drain_phase=Slot.of(drain) if drain is not None else Slot.empty(), slots_depth=_S2_PIPELINE_SLOTS),)
        elif (spec.phase == "decode" or spec.query_tokens <= _S2_SHORT_PREFILL_Q_MAX) and s2_depth >= _S2_PIPELINE_SLOTS and not stage_links:
            # Ping-pong S2 buffers let the next load and QK run during the preceding PV.
            # Each pipe stage retains its own issue order, and the epilogue joins both batches.
            middle = _ceil_div(s2_depth, _S2_PIPELINE_SLOTS)
            body = stages[s2_start:s2_end]
            next_batch = [_s2_batch(stage, middle, s2_depth, s2_depth) for stage in body]
            stages[s2_start:s2_end] = [_s2_batch(stage, 0, middle, s2_depth) for stage in body] + next_batch
            edges.extend(SyncEdge(a.stage_id, b.stage_id) for a, b in zip(body, next_batch, strict=True))
            edges.extend(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(next_batch))
            # The same owners publish score and PV on one Fixpipe and reuse the paired flags.
            edges.append(SyncEdge("pv_fixpipe", "score_fixpipe_next"))
            if paired_sync_ms:
                edges.append(SyncEdge("pv_fixpipe_sync", "score_fixpipe_sync_next", "paired_ffts"))
            edges.append(SyncEdge(next_batch[-1].stage_id, "normalize"))
        if decode_schedule:
            edges.extend(cv_edges)
        total = total if total is not None else _total(stages, precision)
        copied = tuple(access for stage in stages for access in stage.hbm_accesses)
        hits = sum(access.hit_bytes for access in copied)
        misses = sum(access.miss_bytes for access in copied)
        gm_workspace_peak = (
            (workspace_total_bytes if (score_via_gm or pv_via_gm or probability_via_gm) else 0)
            + partial_bytes
        )
        score_ub_bytes = (
            _ceil_div(state_rows, aiv_split) * _align(s2, _SCORE_UB_ALIGN) * _FP32_BYTES
            if not score_via_gm else 0
        )
        ub_peak = (
            min(arch.ub_bytes, state_bytes + max(antiquant_ub_peak, score_ub_bytes))
            if (aivs and pairs) else 0
        )
        memory_delta = MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, gm_workspace_peak),
            ub_peak_bytes=ub_peak,
            l2_hit_bytes=hits, l2_miss_bytes=misses,
            hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
        )
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
        ))
        setup_us = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / 1000 if pairs else 0.0
        cube_us = total.total_aic_flops / (hw.native_cube_peak_tflops(precision) * 1e6) if pairs else 0.0
        vector_us = total.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write_us = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm_us = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
        pipe_us = max(
            (amount * 1e6 / arch.chip_pipe_rate(pipe) for pipe, amount in (
                ("mte1", total.mte1_bytes),
                ("mte2_aic", total.mte2_aic_bytes),
                ("mte2_aiv", total.mte2_aiv_bytes),
                ("mte3", total.mte3_bytes),
                ("fixpipe", total.fixpipe_bytes),
                ("l2", sum(access.hit_bytes for access in copied if not access.l2_hits_on_copy_pipe)),
            ) if amount),
            default=0.0,
        )
        compute_us = max(cube_us, vector_us, pipe_us)
        bound = TheoreticalLowerBound(compute_us, hbm_us, link_us, setup_us,
                                      l_star_us=max(compute_us, hbm_us, link_us, setup_us))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag", total, lineage,
            stream,
            emitted_ports=ports, stages=() if waves else tuple(stages),
            sync_edges=() if waves else tuple(edges), tile_waves=waves, use_c11_wave_accel=bool(waves),
            floor=LowerBoundFloor(setup_ms=setup_us / 1000, provenance="hardware_invocation"),
            memory_delta=memory_delta, useful_flops=Metric.present(((precision, 2 * useful * (spec.head_dim + spec.v_head_dim)),)),
        )


ATTENTION_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "attention", frozenset({"attention", "cache_commit", "vector_norm"}),
    frozenset({"fused_infer_attention_score", _GATHER_IMPLEMENTATION, GBSA_GQA_IMPLEMENTATION,
               cann_symbols.KvRmsNormRopeCacheV2, *_QFA_IMPLEMENTATIONS.values()}) | _ATTENTION_TRITON_IDS,
    _AttentionPhysics(),
    declared_feature_flags=TRITON_BUFFER_FEATURE_FLAGS,
    supports_periodic_waves=True,
    upstream_sources=(_CALLER_ATTENTION_ATTENTION_V1_PY.relative_path, _CALLER_ATTENTION_ATTENTION_C8_MXFP_PY.relative_path),
)
