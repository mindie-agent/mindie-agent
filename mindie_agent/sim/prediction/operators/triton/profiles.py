# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Triton kernel launch profiles expressed in per-program work and live storage."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from math import prod
from re import IGNORECASE, compile
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, ModelingError, PortName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics, SpeculationSamplingSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

SPLIT_QKV_UB_BYTES = 85 * 1024
_FP32_BYTES = 4
_WORD_BYTES: Final = 4
_INDEX64_BYTES: Final = 8
_NGRAM_SCAN_TILE = 128
_SUPER_KERNEL = compile(r"(?:^sk_[0-9a-z]|super[_ -]?kernel|updatable[_ -]?graph)", IGNORECASE)


class TritonKernel(StrEnum):
    ROPE = "_triton_rope"
    SPLIT_QKV = "split_qkv_rmsnorm_rope_kernel"
    SPLIT_QKV_SIMT = "split_qkv_rmsnorm_rope_simt_kernel"
    MAP_EXPERTS = "_map_to_physical_kernel"
    RECORD_EXPERT_TOKENS = "_record_expert_tokens_kernel"
    NGRAM_SCAN = "_ngram_scan_kernel"
    NGRAM_FINALIZE = "_ngram_finalize_kernel"
    SELECTOR_WALK = "_selector_walk_kernel_ascend"
    UPDATE_COMPUTED_TOKENS = "_post_update_num_computed_tokens_kernel"
    WRITE_OUTPUT = "_write_output"
    PREPARE_GDN = "_prepare_gdn_kernel"
    SPLIT_QKVZBA = "fused_qkvzba_split_reshape_cat_kernel"
    FUSED_MERGE = "_fused_merge_kernel"
    DCP_LOCAL_SEQ_LENS = "_dcp_local_seq_lens_kernel"
    PACK_PROMPT_MASK = "_pack_prompt_bin_mask_kernel"
    BINCOUNT = "_bincount_kernel"
    PACK_T1_PEER = "_pack_t1_peer"
    PENALTIES = "_penalties_kernel"


@dataclass(frozen=True, slots=True)
class TritonTransfer:
    """Rows with independent transfer granularity and address issue requirements.

    A strided region starts at the first row's address. An indirect row has an
    independent address and may hold a contiguous payload after index resolution.
    Conflict degree describes serial issues per participating row.
    """

    rows: int
    row_bytes: int
    pattern: Literal["contiguous", "strided", "indirect"] = "contiguous"
    stride_bytes: int = 0
    index_bytes: Literal[0, 4, 8] = 0
    masked: bool = False
    bank_conflict_degree: int = 1
    operand_port: Slot[PortName] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.row_bytes <= 0 or self.index_bytes not in (0, 4, 8):
            raise ModelingError("triton_invalid_transfer_shape")
        if self.pattern not in ("contiguous", "strided", "indirect"):
            raise ModelingError("triton_invalid_transfer_pattern")
        if self.pattern == "strided" and self.stride_bytes < self.row_bytes:
            raise ModelingError("triton_invalid_transfer_stride")
        if self.pattern != "strided" and self.stride_bytes:
            raise ModelingError("triton_unexpected_transfer_stride")
        if self.bank_conflict_degree < 1 or (self.bank_conflict_degree > 1 and self.pattern != "indirect"):
            raise ModelingError("triton_invalid_bank_conflict_degree")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rows": self.rows, "row_bytes": self.row_bytes, "pattern": self.pattern,
            "stride_bytes": self.stride_bytes, "index_bytes": self.index_bytes,
            "masked": self.masked, "bank_conflict_degree": self.bank_conflict_degree,
            "operand_port": encode(self.operand_port),
        }


@dataclass(frozen=True, slots=True)
class TritonDot:
    """One mixed AIV/Cube dot tile with an FP32 accumulator, including repeated tiles."""

    m: int
    n: int
    k: int
    operand_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    repeats: int = 1

    def __post_init__(self) -> None:
        if min(self.m, self.n, self.k, self.repeats) <= 0 or self.operand_dtype not in ("bf16", "fp16", "fp32"):
            raise ModelingError("triton_invalid_dot_tile")

    @property
    def operand_bytes(self) -> tuple[int, int]:
        size = _FP32_BYTES if self.operand_dtype == "fp32" else 2
        return self.m * self.k * size, self.k * self.n * size

    @property
    def accumulator_bytes(self) -> int:
        return self.m * self.n * _FP32_BYTES

    @property
    def flops(self) -> int:
        return 2 * self.m * self.n * self.k

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"m": self.m, "n": self.n, "k": self.k, "operand_dtype": self.operand_dtype, "repeats": self.repeats}


@dataclass(frozen=True, slots=True)
class TritonProgramWork:
    """Live UB storage and work for a single program ID.

    The primary UB budget includes one copy of the buffered tiles. Extra slots
    duplicate only those tiles. Dot handoff storage is budgeted by the engine.
    """

    reads: tuple[TritonTransfer, ...] = ()
    writes: tuple[TritonTransfer, ...] = ()
    vector_ops: int = 0
    reduction_ops: int = 0
    sfu_ops: int = 0
    scalar_ops: int = 0
    simt_instructions: int = 0
    epilogue_ops: int = 0
    ub_working_bytes: int = 0
    buffered_bytes: int = 0
    dots: tuple[TritonDot, ...] = ()
    atomic_updates: int = 0
    atomic_contention: int = 1
    vector_precision: Literal["fp32"] | None = None

    def __post_init__(self) -> None:
        if min(self.vector_ops, self.reduction_ops, self.sfu_ops, self.scalar_ops, self.simt_instructions,
               self.epilogue_ops, self.ub_working_bytes, self.buffered_bytes, self.atomic_updates) < 0:
            raise ModelingError("triton_negative_program_work")
        if self.buffered_bytes > self.ub_working_bytes or self.atomic_contention < 1:
            raise ModelingError("triton_invalid_program_storage_or_contention")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "reads": encode(self.reads), "writes": encode(self.writes), "dots": encode(self.dots),
            "vector_ops": self.vector_ops, "reduction_ops": self.reduction_ops, "sfu_ops": self.sfu_ops,
            "scalar_ops": self.scalar_ops, "simt_instructions": self.simt_instructions,
            "epilogue_ops": self.epilogue_ops, "ub_working_bytes": self.ub_working_bytes,
            "buffered_bytes": self.buffered_bytes, "atomic_updates": self.atomic_updates,
            "atomic_contention": self.atomic_contention, "vector_precision": encode(self.vector_precision),
        }


@dataclass(frozen=True, slots=True)
class TritonSharedRead:
    """A read of the same contiguous row by consecutive program IDs in each group."""

    row_bytes: int
    programs_per_row: int

    def __post_init__(self) -> None:
        if min(self.row_bytes, self.programs_per_row) <= 0:
            raise ModelingError("triton_invalid_shared_read")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"row_bytes": self.row_bytes, "programs_per_row": self.programs_per_row}


@dataclass(frozen=True, slots=True)
class TritonProgramSpec:
    """One Triton launch, optionally with a masked last program and shared L2 reads."""

    implementation_id: str
    grid_programs: int
    work: TritonProgramWork
    tail_work: TritonProgramWork | None = None
    shared_read: TritonSharedRead | None = None
    buffers: Literal[1, 2] = 1

    def __post_init__(self) -> None:
        if not self.implementation_id or self.grid_programs < 0 or self.buffers not in (1, 2):
            raise ModelingError("triton_invalid_launch")
        if _SUPER_KERNEL.search(self.implementation_id):
            raise ModelingError(
                f"super_kernel_deferred_v0_2_1: unsupported Triton capability {self.implementation_id}"
            )
        if not self.grid_programs and self.tail_work is not None:
            raise ModelingError("triton_tail_without_grid")
        if self.tail_work is not None and self.tail_work.dots != self.work.dots:
            raise ModelingError("triton_tail_dot_tiles_must_match")
        if self.tail_work is not None and self.tail_work.vector_precision != self.work.vector_precision:
            raise ModelingError("triton_tail_vector_precision_must_match")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation_id": encode(self.implementation_id), "grid_programs": self.grid_programs,
            "work": encode(self.work), "tail_work": encode(self.tail_work), "shared_read": encode(self.shared_read),
            "buffers": self.buffers,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class TritonKernelSpec(VectorNormKernelSpec):
    """Bind explicit Triton launch geometry through the existing AIV spec kind."""

    program: TritonProgramSpec

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {**VectorNormKernelSpec.canonical_fields(self, encode), "program": encode(self.program)}


@dataclass(frozen=True, slots=True)
class RopeGeometry:
    tokens: int
    query_heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    element_bytes: int = 2
    coefficient_bytes: int = 2


@dataclass(frozen=True, slots=True)
class TileGeometry:
    """Flat work tiled into blocks with a short final program when needed."""

    elements: int
    block_size: int
    index_bytes: Literal[4, 8] | None = None
    atomic_contention: int = 1


@dataclass(frozen=True, slots=True)
class NgramGeometry:
    requests: int
    history_tokens: int
    ngram_size: int
    draft_tokens: int
    scan_tile: int = _NGRAM_SCAN_TILE
    token_bytes: int = 4


@dataclass(frozen=True, slots=True)
class TreeWalkGeometry:
    requests: int
    depth: int
    branches: int
    score_bytes: int = 4
    probabilistic: bool = False


@dataclass(frozen=True, slots=True)
class OutputGeometry:
    rows: int
    row_bytes: int
    rows_per_program: int = 1
    destination_stride_bytes: int = 0
    index_bytes: Literal[4, 8] = 4


@dataclass(frozen=True, slots=True)
class GdnPrepareGeometry:
    requests: int
    tokens_per_request: int
    query_row_bytes: int
    state_slots_per_request: int
    index_bytes: Literal[4, 8] = 4
    query_copies: int = 1


@dataclass(frozen=True, slots=True)
class PackedQkvzbaGeometry:
    tokens: int
    q_width: int
    k_width: int
    v_width: int
    z_width: int
    b_width: int
    a_width: int
    element_bytes: int = 2


@dataclass(frozen=True, slots=True)
class MergeGeometry:
    rows: int
    width: int
    splits: int
    input_bytes: int = 2
    output_bytes: int = 2


@dataclass(frozen=True, slots=True)
class PenaltyGeometry:
    rows: int
    vocab_size: int
    logit_bytes: int = 4
    vocab_tile: int = 1024


TritonProfileGeometry = (
    RopeGeometry | TileGeometry | NgramGeometry | TreeWalkGeometry | OutputGeometry
    | GdnPrepareGeometry | PackedQkvzbaGeometry | MergeGeometry | PenaltyGeometry
)


@dataclass(frozen=True, slots=True)
class TritonKernelProfile:
    """An identified Triton kernel with launch work resolved for a specific tensor shape."""

    kernel: TritonKernel
    program: TritonProgramSpec


def _tiled(kernel: TritonKernel, elements: int, block: int,
           build: Callable[[int, bool], TritonProgramWork]) -> TritonProgramSpec:
    if elements < 0 or block <= 0:
        raise ModelingError("triton_invalid_tiling")
    full, tail = divmod(elements, block)
    if not elements:
        return TritonProgramSpec(kernel, 0, TritonProgramWork())
    if not full:
        return TritonProgramSpec(kernel, 1, build(tail, True))
    return TritonProgramSpec(kernel, full + bool(tail), build(block, False),
                             tail_work=build(tail, True) if tail else None)


def _rope(kernel: TritonKernel, g: RopeGeometry) -> TritonProgramSpec:
    if (min(g.query_heads, g.head_dim, g.rotary_dim, g.element_bytes, g.coefficient_bytes) <= 0
            or g.kv_heads < 0 or (not g.kv_heads and kernel != TritonKernel.ROPE)
            or g.rotary_dim > g.head_dim or g.rotary_dim % 2):
        raise ModelingError("triton_invalid_rotary_geometry")
    heads = g.query_heads + g.kv_heads
    coeff = g.rotary_dim * g.coefficient_bytes  # Sine and cosine each hold rotary_dim/2 elements.
    if kernel == TritonKernel.ROPE:
        data = g.rotary_dim * g.element_bytes
        return TritonProgramSpec(kernel, g.tokens * heads, TritonProgramWork(
            reads=(TritonTransfer(1, data),), writes=(TritonTransfer(1, data),),
            vector_ops=3 * g.rotary_dim, ub_working_bytes=2 * data + coeff,
        ), shared_read=TritonSharedRead(coeff, heads))

    qkv = (g.query_heads + 2 * g.kv_heads) * g.head_dim * g.element_bytes
    weights = TritonTransfer(2, g.head_dim * g.element_bytes)
    outputs = tuple(TritonTransfer(1, count * g.head_dim * g.element_bytes)
                    for count in (g.query_heads, g.kv_heads, g.kv_heads))
    normalized = heads * g.head_dim
    # Square, scale, weight multiply, reductions, rsqrt, and rotary multiply/add.
    alu = 3 * normalized + 3 * heads * g.rotary_dim
    reductions = heads * (g.head_dim - 1)
    simt = kernel == TritonKernel.SPLIT_QKV_SIMT
    live = qkv + normalized * _FP32_BYTES + weights.rows * weights.row_bytes + coeff
    return TritonProgramSpec(kernel, g.tokens, TritonProgramWork(
        reads=(TritonTransfer(1, qkv), weights), writes=outputs, vector_ops=0 if simt else alu,
        reduction_ops=0 if simt else reductions, sfu_ops=0 if simt else heads,
        # One SIMT warp instruction per issued 32-lane group, including short reductions.
        simt_instructions=(alu + reductions + 31) // 32 + heads if simt else 0,
        ub_working_bytes=max(SPLIT_QKV_UB_BYTES - qkv, live), buffered_bytes=qkv,
        vector_precision="fp32",
    ), buffers=2, shared_read=TritonSharedRead(coeff, 1))


def _indexed(kernel: TritonKernel, g: TileGeometry) -> TritonProgramSpec:
    index_bytes = g.index_bytes or (8 if kernel == TritonKernel.RECORD_EXPERT_TOKENS else 4)

    def build(count: int, masked: bool) -> TritonProgramWork:
        indices = TritonTransfer(count, index_bytes)
        if kernel == TritonKernel.MAP_EXPERTS:
            return TritonProgramWork(
                reads=(indices, TritonTransfer(count, _WORD_BYTES, "indirect", index_bytes=index_bytes, masked=masked)),
                writes=(TritonTransfer(count, _WORD_BYTES),), vector_ops=count,
                ub_working_bytes=count * (index_bytes + 2 * _WORD_BYTES),
            )
        if kernel in (TritonKernel.RECORD_EXPERT_TOKENS, TritonKernel.BINCOUNT):
            counters = TritonTransfer(count, _WORD_BYTES, "indirect", index_bytes=index_bytes, masked=masked)
            # Prompt tokens also set their vocabulary flags in the sampling bincount.
            prompt_flags = (TritonTransfer(count, 1, "indirect", index_bytes=index_bytes, masked=True),)
            writes = (counters, *prompt_flags) if kernel == TritonKernel.BINCOUNT else (counters,)
            return TritonProgramWork(
                reads=(indices, counters), writes=writes, vector_ops=count,
                ub_working_bytes=count * (index_bytes + _WORD_BYTES),
                atomic_updates=count, atomic_contention=g.atomic_contention,
            )
        if kernel == TritonKernel.UPDATE_COMPUTED_TOKENS:
            state = TritonTransfer(count, _WORD_BYTES, "indirect", index_bytes=index_bytes, masked=masked)
            return TritonProgramWork(
                reads=(indices, TritonTransfer(count, _WORD_BYTES), state), writes=(state,), vector_ops=count,
                ub_working_bytes=count * (index_bytes + 2 * _WORD_BYTES),
            )
        if kernel == TritonKernel.PACK_PROMPT_MASK:
            flags = TritonTransfer(count, 32, "indirect", index_bytes=index_bytes, masked=masked)
            return TritonProgramWork(reads=(indices, flags), writes=(TritonTransfer(count, _WORD_BYTES),),
                                     vector_ops=63 * count, ub_working_bytes=count * (index_bytes + 32 + _WORD_BYTES))
        lengths = TritonTransfer(count, _WORD_BYTES, masked=masked)
        # Divide into full chunks, distribute chunks to ranks, clip the remainder.
        return TritonProgramWork(reads=(lengths,), writes=(lengths,), vector_ops=7 * count,
                                 ub_working_bytes=2 * count * _WORD_BYTES)

    return _tiled(kernel, g.elements, g.block_size, build)


def _ngram(kernel: TritonKernel, g: NgramGeometry) -> TritonProgramSpec:
    if min(g.ngram_size, g.draft_tokens, g.scan_tile, g.token_bytes) <= 0 or g.history_tokens < 0:
        raise ModelingError("triton_invalid_ngram_geometry")
    candidates = max(0, g.history_tokens - g.ngram_size)
    scalars = TritonTransfer(3, _WORD_BYTES)
    if kernel == TritonKernel.NGRAM_SCAN and candidates:
        history = TritonTransfer(1, g.history_tokens * g.token_bytes)
        live = min(g.history_tokens, g.scan_tile + 2 * g.ngram_size - 1)
        work = TritonProgramWork(
            reads=(history, scalars), writes=(TritonTransfer(1, _WORD_BYTES),),
            vector_ops=candidates * g.ngram_size, reduction_ops=candidates * g.ngram_size,
            scalar_ops=2 * ((candidates + g.scan_tile - 1) // g.scan_tile),  # INT64 window offsets.
            ub_working_bytes=live * g.token_bytes + min(candidates, g.scan_tile) * _WORD_BYTES,
        )
    elif kernel == TritonKernel.NGRAM_FINALIZE:
        tokens = min(candidates, g.draft_tokens)
        payload = (TritonTransfer(1, tokens * g.token_bytes, "indirect", index_bytes=8, masked=True),) if tokens else ()
        work = TritonProgramWork(
            reads=(scalars, *payload), writes=(TritonTransfer(g.draft_tokens, g.token_bytes),),
            vector_ops=g.draft_tokens, scalar_ops=1,
            ub_working_bytes=(tokens + g.draft_tokens) * g.token_bytes + 3 * _WORD_BYTES,
        )
    else:
        work = TritonProgramWork(reads=(scalars,), writes=(TritonTransfer(1, _WORD_BYTES),),
                                 scalar_ops=1, ub_working_bytes=4 * _WORD_BYTES)
    return TritonProgramSpec(kernel, g.requests, work)


# Temperature scale, Gumbel addition, NaN comparison and masked choice.
_SELECTOR_PROBABILISTIC_VECTOR_OPS = 4
_SELECTOR_GREEDY_VECTOR_OPS = 2


def _selector(g: TreeWalkGeometry) -> TritonProgramSpec:
    # _selector_walk_kernel_ascend reads one predecessor row per position.
    # It publishes the entire realized row for rejection sampling.
    token_bytes = 2 * _WORD_BYTES
    scores = TritonTransfer(g.depth, g.branches * g.score_bytes, "indirect")
    candidates = TritonTransfer(g.depth, g.branches * token_bytes)
    selected = TritonTransfer(g.depth, token_bytes, "indirect")
    state = TritonTransfer(1, _WORD_BYTES)
    temperature = TritonTransfer(1, _FP32_BYTES, "indirect")
    seed = TritonTransfer(1, token_bytes, "indirect")
    positions = (TritonTransfer(g.depth, token_bytes),) if g.probabilistic else ()
    # Greedy reduces the NaN mask then the choice scores. The Gumbel
    # branch transforms uniform -> noise -> scaled scores before argmax.
    reductions = 1 if g.probabilistic else 2
    vector_ops = _SELECTOR_PROBABILISTIC_VECTOR_OPS if g.probabilistic else _SELECTOR_GREEDY_VECTOR_OPS
    return TritonProgramSpec(TritonKernel.SELECTOR_WALK, g.requests, TritonProgramWork(
        reads=(state, temperature, seed, scores, candidates, selected, *positions),
        writes=(TritonTransfer(g.depth, token_bytes), TritonTransfer(g.depth, scores.row_bytes)),
        reduction_ops=g.depth * reductions * (g.branches - 1),
        vector_ops=g.depth * g.branches * vector_ops,
        sfu_ops=g.depth * g.branches * 2 if g.probabilistic else 0,
        scalar_ops=g.depth,
        ub_working_bytes=scores.row_bytes + candidates.row_bytes + state.row_bytes
        + temperature.row_bytes + seed.row_bytes,
    ))


def _write_output(g: OutputGeometry) -> TritonProgramSpec:
    def build(rows: int, masked: bool) -> TritonProgramWork:
        source = TritonTransfer(rows, g.row_bytes)
        destination = (TritonTransfer(rows, g.row_bytes, "strided", g.destination_stride_bytes)
                       if g.destination_stride_bytes else source)
        return TritonProgramWork(
            reads=(TritonTransfer(1, 2 * g.index_bytes, masked=masked), source), writes=(destination,),
            scalar_ops=g.index_bytes // 4, ub_working_bytes=rows * g.row_bytes + 2 * g.index_bytes,
        )

    return _tiled(TritonKernel.WRITE_OUTPUT, g.rows, g.rows_per_program, build)


def _gdn_prepare(g: GdnPrepareGeometry) -> TritonProgramSpec:
    if g.query_copies < 0:
        raise ModelingError("triton_invalid_gdn_query_copies")
    query = TritonTransfer(g.tokens_per_request, g.query_row_bytes)
    slots = TritonTransfer(g.state_slots_per_request, g.index_bytes, "indirect", index_bytes=g.index_bytes)
    # State/conv indices, sequence masks and length/token counters.
    state = TritonTransfer(g.state_slots_per_request, 2 * _WORD_BYTES)
    per_token = TritonTransfer(g.tokens_per_request, _WORD_BYTES)
    counters = TritonTransfer(6, _WORD_BYTES)
    return TritonProgramSpec(TritonKernel.PREPARE_GDN, g.requests, TritonProgramWork(
        reads=(slots, TritonTransfer(1, 2 * _WORD_BYTES), query),
        writes=(state, per_token, counters, *((query,) * g.query_copies)),
        vector_ops=3 * g.state_slots_per_request + 2 * g.tokens_per_request,
        ub_working_bytes=(query.rows * query.row_bytes + slots.rows * (slots.row_bytes + state.row_bytes)
                          + (per_token.rows + counters.rows) * _WORD_BYTES),
    ))


def _split_qkvzba(g: PackedQkvzbaGeometry) -> TritonProgramSpec:
    widths = (g.q_width, g.k_width, g.v_width, g.z_width, g.b_width, g.a_width)
    if min(*widths, g.element_bytes) <= 0:
        raise ModelingError("triton_invalid_qkvzba_geometry")
    qkv = g.q_width + g.k_width + g.v_width
    size = sum(widths) * g.element_bytes
    return TritonProgramSpec(TritonKernel.SPLIT_QKVZBA, g.tokens, TritonProgramWork(
        reads=(TritonTransfer(1, size),),
        writes=tuple(TritonTransfer(1, width * g.element_bytes) for width in (qkv, g.z_width, g.b_width, g.a_width)),
        ub_working_bytes=2 * size,
    ))


def _merge(g: MergeGeometry) -> TritonProgramSpec:
    partial = TritonTransfer(g.splits, g.width * g.input_bytes)
    lse = TritonTransfer(g.splits, _FP32_BYTES)
    # Per incoming split: max, two relative exponentials, weighted sum and
    # normalization update. The running vector and LSE state are FP32.
    updates = g.splits - 1
    live = 2 * (g.width * _FP32_BYTES + _FP32_BYTES)
    return TritonProgramSpec(TritonKernel.FUSED_MERGE, g.rows, TritonProgramWork(
        reads=(partial, lse), writes=(TritonTransfer(1, g.width * g.output_bytes),),
        vector_ops=updates * (3 * g.width + 5) + (g.width if updates else 0),
        reduction_ops=updates, sfu_ops=2 * updates + bool(updates),
        ub_working_bytes=live + partial.row_bytes + lse.row_bytes,
        buffered_bytes=partial.row_bytes + lse.row_bytes, vector_precision="fp32",
    ), buffers=2)


def _pack_peer(g: OutputGeometry) -> TritonProgramSpec:
    def build(count: int, masked: bool) -> TritonProgramWork:
        # Pack one FP32 LSE word alongside the payload for each peer row.
        return TritonProgramWork(
            reads=(TritonTransfer(count, g.row_bytes), TritonTransfer(count, _FP32_BYTES, masked=masked)),
            writes=(TritonTransfer(count, g.row_bytes + _FP32_BYTES),),
            ub_working_bytes=count * (g.row_bytes + _FP32_BYTES),
        )

    return _tiled(TritonKernel.PACK_T1_PEER, g.rows, g.rows_per_program, build)


def _penalties(g: PenaltyGeometry) -> TritonProgramSpec:
    if min(g.vocab_size, g.vocab_tile) <= 0:
        raise ModelingError("triton_invalid_penalty_vocabulary")
    logits = TritonTransfer(g.vocab_size, g.logit_bytes)
    words = (g.vocab_size + 31) // 32
    return TritonProgramSpec(TritonKernel.PENALTIES, g.rows, TritonProgramWork(
        reads=(logits, TritonTransfer(g.vocab_size, _WORD_BYTES), TritonTransfer(words, _WORD_BYTES),
               TritonTransfer(1, 3 * _FP32_BYTES, "indirect", index_bytes=4)),
        writes=(logits,), vector_ops=8 * g.vocab_size,
        ub_working_bytes=min(g.vocab_size, g.vocab_tile) * (2 * g.logit_bytes + _WORD_BYTES)
        + (min(g.vocab_size, g.vocab_tile) + 31) // 32 * _WORD_BYTES + 3 * _FP32_BYTES,
    ))


def profile_triton_kernel(kernel: TritonKernel | str, geometry: TritonProfileGeometry) -> TritonKernelProfile:
    """Resolve a canonical Triton kernel without a timing or fallback profile."""
    try:
        kernel = TritonKernel(kernel)
    except ValueError as error:
        raise ModelingError(f"triton_profile_unsupported:{kernel}") from error
    match kernel, geometry:
        case TritonKernel.ROPE | TritonKernel.SPLIT_QKV | TritonKernel.SPLIT_QKV_SIMT, RopeGeometry():
            program = _rope(kernel, geometry)
        case (TritonKernel.MAP_EXPERTS | TritonKernel.RECORD_EXPERT_TOKENS | TritonKernel.UPDATE_COMPUTED_TOKENS
              | TritonKernel.DCP_LOCAL_SEQ_LENS | TritonKernel.PACK_PROMPT_MASK | TritonKernel.BINCOUNT), TileGeometry():
            program = _indexed(kernel, geometry)
        case TritonKernel.NGRAM_SCAN | TritonKernel.NGRAM_FINALIZE, NgramGeometry():
            program = _ngram(kernel, geometry)
        case TritonKernel.SELECTOR_WALK, TreeWalkGeometry():
            program = _selector(geometry)
        case TritonKernel.WRITE_OUTPUT, OutputGeometry():
            program = _write_output(geometry)
        case TritonKernel.PREPARE_GDN, GdnPrepareGeometry():
            program = _gdn_prepare(geometry)
        case TritonKernel.SPLIT_QKVZBA, PackedQkvzbaGeometry():
            program = _split_qkvzba(geometry)
        case TritonKernel.FUSED_MERGE, MergeGeometry():
            program = _merge(geometry)
        case TritonKernel.PACK_T1_PEER, OutputGeometry():
            program = _pack_peer(geometry)
        case TritonKernel.PENALTIES, PenaltyGeometry():
            program = _penalties(geometry)
        case _:
            raise ModelingError(f"triton_profile_geometry_mismatch:{kernel}:{type(geometry).__name__}")
    return TritonKernelProfile(kernel, program)


_INDEXED_OUTPUTS = MappingProxyType({
    TritonKernel.MAP_EXPERTS: "physical_ids",
    TritonKernel.RECORD_EXPERT_TOKENS: "expert_load",
    TritonKernel.DCP_LOCAL_SEQ_LENS: "local_seq_lens",
    TritonKernel.UPDATE_COMPUTED_TOKENS: "request_indices",
    TritonKernel.PACK_PROMPT_MASK: "prompt_bin_mask",
    TritonKernel.BINCOUNT: "all_token_ids",
})


def _element_bytes(layout: PhysicalTensorLayout) -> int:
    size = dtype_bytes(canonical_format(layout.dtype))
    if size != int(size):
        raise ModelingError(f"triton_requires_whole_byte_elements:{layout.name}:{layout.dtype}")
    return int(size)


def _index_bytes(layout: PhysicalTensorLayout) -> Literal[4, 8]:
    if layout.dtype in {"int32", "uint32"}:
        return _WORD_BYTES
    if layout.dtype in {"int64", "uint64"}:
        return _INDEX64_BYTES
    raise ModelingError(f"triton_invalid_index_dtype:{layout.name}:{layout.dtype}")


@dataclass(frozen=True, slots=True)
class TritonLaunchGeometry:
    atomic_contention: int = 1
    ngram_scan_tile: int = _NGRAM_SCAN_TILE
    rows_per_program: int = 1
    rotary_dim: Slot[int] = EMPTY_SLOT
    q_width: Slot[int] = EMPTY_SLOT
    k_width: Slot[int] = EMPTY_SLOT
    v_width: Slot[int] = EMPTY_SLOT


def _physical_geometry(
    kernel: TritonKernel, op: PhysicalKernelOp, launch: TritonLaunchGeometry,
) -> TritonProfileGeometry:
    # Physical port names carry consumer roles. Trace replay can also bind the
    # same roles directly as layout names.
    def named(layouts: tuple[PhysicalTensorLayout, ...], ports: tuple[TensorPortContract, ...]
              ) -> dict[str, PhysicalTensorLayout]:
        names = {layout.name.rsplit(".", 1)[-1]: layout for layout in layouts}
        if ports:
            names.update((port.port_name, layout) for port, layout in zip(ports, layouts, strict=True))
        return names

    reads, writes = named(op.inputs, op.input_ports), named(op.outputs, op.output_ports)
    attrs = op.logical_attrs
    semantics = op.semantics.value if op.semantics.present else None

    def tensor(role: str, *, output: bool = False) -> PhysicalTensorLayout:
        tensors = writes if output else reads
        if role not in tensors:
            raise ModelingError(f"triton_geometry_tensor_required:{kernel}:{role}")
        layout = tensors[role]
        if not layout.logical_shape or min(layout.logical_shape) <= 0:
            raise ModelingError(f"triton_invalid_tensor_geometry:{kernel}:{role}:{layout.logical_shape}")
        return layout

    def positive(name: str, value: int) -> int:
        if value <= 0:
            raise ModelingError(f"triton_positive_geometry_required:{kernel}:{name}")
        return value

    if kernel in _INDEXED_OUTPUTS:
        iteration = tensor(_INDEXED_OUTPUTS[kernel], output=kernel not in {
            TritonKernel.UPDATE_COMPUTED_TOKENS, TritonKernel.BINCOUNT,
        })
        count = prod(iteration.logical_shape)
        index_role = {
            TritonKernel.MAP_EXPERTS: "topk_ids",
            TritonKernel.RECORD_EXPERT_TOKENS: "expert_tokens",
            TritonKernel.UPDATE_COMPUTED_TOKENS: "request_indices",
            TritonKernel.PACK_PROMPT_MASK: "expanded_idx_mapping",
            TritonKernel.BINCOUNT: "all_token_ids",
            TritonKernel.DCP_LOCAL_SEQ_LENS: "seq_lens",
        }[kernel]
        return TileGeometry(count, positive("block_size", attrs.block_size.value_or(0)),
                            _index_bytes(tensor(index_role)), positive("atomic_contention", launch.atomic_contention))

    match kernel:
        case TritonKernel.ROPE | TritonKernel.SPLIT_QKV | TritonKernel.SPLIT_QKV_SIMT:
            split = kernel != TritonKernel.ROPE
            q, k = tensor("query", output=split), tensor("key", output=split)
            if (len(q.logical_shape) < 3 or len(k.logical_shape) < 3
                    or q.logical_shape[:-2] != k.logical_shape[:-2]
                    or q.logical_shape[-1] != k.logical_shape[-1] or q.dtype != k.dtype):
                raise ModelingError(f"triton_invalid_qk_geometry:{kernel}")
            q_heads, head = q.logical_shape[-2:]
            kv_heads = k.logical_shape[-2]
            coefficient = tensor("cos_sin_cache")
            rotary_width = semantics.rotary_dim if isinstance(semantics, RotaryPositionalSemantics) else coefficient.logical_shape[-1]
            rotary = positive("rotary_dim", launch.rotary_dim.value_or(rotary_width))
            tokens = prod(q.logical_shape[:-2])
            if split:
                value, packed = tensor("value", output=True), tensor("qkv")
                if (value.logical_shape != k.logical_shape or value.dtype != q.dtype or packed.dtype != q.dtype
                        or prod(packed.logical_shape) != tokens * (q_heads + 2 * kv_heads) * head):
                    raise ModelingError(f"triton_invalid_packed_qkv_geometry:{kernel}")
            elif any((layout.logical_shape, layout.dtype) != (out.logical_shape, out.dtype)
                     for layout, out in ((q, tensor("query", output=True)), (k, tensor("key", output=True)))):
                raise ModelingError("triton_invalid_inplace_rotary_geometry")
            return RopeGeometry(tokens, q_heads, kv_heads, head, rotary, _element_bytes(q),
                                _element_bytes(coefficient))
        case TritonKernel.NGRAM_SCAN | TritonKernel.NGRAM_FINALIZE:
            requests = prod(tensor("idx_mapping_ptr").logical_shape)
            history = tensor("token_ids_ptr")
            draft = tensor("drafts_ptr", output=True).logical_shape[-1] if kernel == TritonKernel.NGRAM_FINALIZE else 0
            span = attrs.history_tokens.value_or(attrs.sequence_length.value_or(-1))
            if not 0 <= span <= history.logical_shape[-1]:
                raise ModelingError(f"triton_invalid_ngram_history:{kernel}:{span}")
            return NgramGeometry(requests, span, positive("ngram_size", attrs.max_n.value_or(0)),
                                 positive("draft_tokens", attrs.k.value_or(draft)),
                                 scan_tile=positive("BLOCK_L", launch.ngram_scan_tile),
                                 token_bytes=_index_bytes(history))
        case TritonKernel.SELECTOR_WALK:
            scores = tensor("scores")
            candidate = tensor("candidates")
            if len(scores.logical_shape) != 3 or scores.logical_shape != candidate.logical_shape:
                raise ModelingError("triton_invalid_selector_shape")
            requests, depth, branches = scores.logical_shape
            return TreeWalkGeometry(requests, depth, branches, _element_bytes(scores),
                                    attrs.sample_probabilistic.value_or(isinstance(semantics, SpeculationSamplingSemantics) and semantics.consumes_rng))
        case TritonKernel.WRITE_OUTPUT | TritonKernel.PACK_T1_PEER:
            payload = tensor("source" if kernel == TritonKernel.WRITE_OUTPUT else "output_words")
            rows, *row_shape = payload.logical_shape
            row_bytes = prod(row_shape) * _element_bytes(payload)
            index_bytes = _index_bytes(tensor("query_ends")) if kernel == TritonKernel.WRITE_OUTPUT else _WORD_BYTES
            return OutputGeometry(rows, row_bytes, positive("rows_per_program", launch.rows_per_program),
                                  attrs.destination_stride_bytes.value_or(0), index_bytes)
        case TritonKernel.PREPARE_GDN:
            query, table = tensor("query"), tensor("block_table")
            if len(query.logical_shape) < 2 or len(table.logical_shape) != 2:
                raise ModelingError("triton_invalid_gdn_prepare_ports")
            requests, slots = table.logical_shape
            if prod(tensor("seq_lens").logical_shape) != requests or query.logical_shape[0] % requests:
                raise ModelingError("triton_invalid_gdn_request_geometry")
            copies = sum(role in writes for role in ("spec_query", "non_spec_query", "prefill_query"))
            return GdnPrepareGeometry(requests, query.logical_shape[0] // requests,
                                      prod(query.logical_shape[1:]) * _element_bytes(query), slots,
                                      _index_bytes(table), attrs.query_copies.value_or(copies))
        case TritonKernel.SPLIT_QKVZBA:
            packed = tensor("packed_qkvzba")
            tokens = prod(packed.logical_shape[:-1])
            widths = tuple(prod(tensor(role, output=True).logical_shape) // tokens for role in ("mixed_qkv", "z", "b", "a"))
            q_width = positive("q_width", launch.q_width.value_or(0))
            k_width = positive("k_width", launch.k_width.value_or(0))
            v_width = positive("v_width", launch.v_width.value_or(0))
            if widths[0] != q_width + k_width + v_width or packed.logical_shape[-1] != sum(widths) or any(
                prod(tensor(role, output=True).logical_shape) != tokens * width
                for role, width in zip(("mixed_qkv", "z", "b", "a"), widths, strict=True)
            ):
                raise ModelingError("triton_invalid_packed_qkvzba_ports")
            return PackedQkvzbaGeometry(tokens, q_width, k_width, v_width, widths[1], widths[2], widths[3], _element_bytes(packed))
        case TritonKernel.FUSED_MERGE:
            out = tensor("out", output=True)
            partial, lse = tensor("partial_out"), tensor("partial_lse")
            width = out.logical_shape[-1]
            rows = prod(out.logical_shape[:-1])
            splits, rem = divmod(prod(partial.logical_shape), rows * width)
            if (rem or not splits or partial.logical_shape[-1] != width
                    or prod(lse.logical_shape) != rows * splits or lse.dtype != "fp32"):
                raise ModelingError("triton_invalid_merge_ports")
            return MergeGeometry(rows, width, splits, _element_bytes(partial), _element_bytes(out))
        case TritonKernel.PENALTIES:
            logits = tensor("logits")
            return PenaltyGeometry(prod(logits.logical_shape[:-1]), logits.logical_shape[-1], _element_bytes(logits))
        case _:
            raise ModelingError(f"triton_profile_unsupported:{kernel}")


def triton_program_for_op(
    op: PhysicalKernelOp, launch: TritonLaunchGeometry = TritonLaunchGeometry(),
) -> TritonProgramSpec:
    """Bind a Triton profile to physical operands and the launch declaration."""
    abi = op.validate_executable_abi()
    labels = (abi.implementation_id, abi.aclnn_symbol, abi.abi_id, *abi.device_kernel_expansion, *abi.active_feature_flags)
    if deferred := next((label for label in labels if _SUPER_KERNEL.search(label)), ""):
        raise ModelingError(f"super_kernel_deferred_v0_2_1: unsupported Triton capability {deferred}")
    try:
        kernel = TritonKernel(abi.implementation_id)
    except ValueError as error:
        raise ModelingError(f"triton_profile_unsupported:{abi.implementation_id}") from error
    if abi.launch_path != "triton" or not isinstance(op.spec, VectorNormKernelSpec):
        raise ModelingError(f"triton_invalid_profile_binding:{op.occurrence_key}:{kernel}")
    geometry = _physical_geometry(kernel, op, launch)
    return profile_triton_kernel(kernel, geometry).program
