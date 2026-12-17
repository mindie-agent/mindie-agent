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

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from math import prod
from re import IGNORECASE, compile
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    TritonDot as TritonDot,
)
from mindie_agent.sim.ir.leaf_specs import (
    TritonProgramSpec as TritonProgramSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    TritonProgramWork as TritonProgramWork,
)
from mindie_agent.sim.ir.leaf_specs import (
    TritonSharedRead as TritonSharedRead,
)
from mindie_agent.sim.ir.leaf_specs import (
    TritonTransfer as TritonTransfer,
)
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics, SpeculationSamplingSemantics
from mindie_agent.sim.ir.physical_plan import LaunchPath, PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

SPLIT_QKV_UB_BYTES: Final[int] = 85 * 1024
_FP32_BYTES: Final[int] = 4
_WORD_BYTES: Final[Literal[4]] = 4
_INDEX64_BYTES: Final[Literal[8]] = 8
_NGRAM_SCAN_TILE: Final[int] = 128
_ROTARY_3D_RANK: Final[int] = 3
_ROPE_VECTOR_OPS_PER_DIM: Final[int] = 3
_ROPE_CAST_OPS_PER_DIM: Final[int] = 2  # Narrow input->FP32 and FP32->narrow output casts.
_ROPE_HALF_DIVISOR: Final[int] = 2  # Half-width sign negation on rotated pairs.
_ROPE_DEFAULT_HEAD_TILE: Final[int] = 8
_ROPE_FP32_LIVE_PLANES: Final[int] = 4
_SPLIT_QKV_NORM_ALU_OPS: Final[int] = 3
_SPLIT_QKV_ROTARY_ALU_OPS: Final[int] = 3
_SPLIT_QKV_WEIGHT_ROWS: Final[int] = 2
_GDN_GATING_BLK_HEADS: Final[int] = 8
_GDN_GATING_BLK_BATCHES: Final[int] = 64
_GDN_GATING_ALU_OPS_PER_ELEM: Final[int] = 7
_GDN_GATING_SFU_OPS_PER_ELEM: Final[int] = 3
_GDN_GATING_LIVE_FP32_PLANES: Final[int] = 4
_L2NORM_MBLOCK: Final[int] = 69
_L2NORM_ALU_OPS_PER_ELEM: Final[int] = 2
_GATED_LAYERNORM_BLOCK_M: Final[int] = 64
_GATED_LAYERNORM_RMS_ALU_OPS: Final[int] = 3
_GATED_LAYERNORM_MEAN_ALU_OPS: Final[int] = 1
_GATED_LAYERNORM_SWISH_ALU_OPS: Final[int] = 2
_PENALTIES_VOCAB_BLOCK_SIZE: Final[int] = 4096
_PENALTIES_BITS_PER_WORD: Final[int] = 32
_PENALTIES_ALU_OPS_PER_ELEM: Final[int] = 8
_PENALTIES_SCALAR_PARAMS: Final[int] = 3
_PACK_MASK_FLAG_BYTES: Final[int] = 32
_PACK_MASK_VECTOR_OPS_PER_WORD: Final[int] = 24
_PACK_MASK_REDUCE_OPS_PER_WORD: Final[int] = 7
_FUSED_MERGE_MAX_BLOCK_D: Final[int] = 512
_MERGE_ELEM_OPS: Final[int] = 3
_MERGE_LSE_OPS: Final[int] = 5
# ops-math conversion/tensor_move/op_api/tensor_move.cpp:27,105-132 (DATA_LIMIT_910B).
_D2D_COPY_LIMIT_BYTES: Final[int] = 400_000
_INPLACE_COPY_IMPL: Final[str] = "aclnnInplaceCopy"
# vllm_ascend/ops/triton/fla/fused_gdn_prepare.py:14-22,79-94 tiling constants.
_FUSED_GDN_PREPARE_BLOCK_SIZE: Final[int] = 1024
_FUSED_GDN_PREPARE_MAX_FULL_ROW_WIDTH: Final[int] = 8192
_FUSED_GDN_PREPARE_MIN_MULTI_ROW_TOKENS: Final[int] = 16
_FUSED_GDN_PREPARE_NARROW_MULTI_ROW_TOKENS: Final[int] = 1024
_FUSED_GDN_PREPARE_LONG_PREFILL_TOKENS: Final[int] = 8192
_FUSED_GDN_PREPARE_LONG_PREFILL_WIDTH: Final[int] = 2048
_FUSED_GDN_PREPARE_LONG_PREFILL_BLOCK_ROWS: Final[int] = 4
_FUSED_GDN_PREPARE_SCALAR_OPS: Final[int] = 6
_SUPER_KERNEL = compile(r"(?:^sk_[0-9a-z]|super[_ -]?kernel|updatable[_ -]?graph)", IGNORECASE)


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def rope_requires_qk_clone(stack: SealedStackState | None) -> bool:
    """Return True when upstream Triton RoPE copies Q/K before in-place rotation (ASCEND_NIGHTLY)."""
    return (
        stack is not None
        and stack.stack_revision.present
        and stack.stack_revision.value == StackReleasePin.ASCEND_NIGHTLY
    )


class _Activation(StrEnum):
    SWISH = "swish"


class _UnsignedIndex(StrEnum):
    UINT32 = "uint32"
    UINT64 = "uint64"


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
    PACK_TOKEN_PEER = "_pack_token_peer"
    PACK_TOKEN_PEER_TILED = "_pack_token_peer_tiled"
    PENALTIES = "_penalties_kernel"


class TritonExtendedKernel(StrEnum):
    """Additional production Triton kernels owned by rotary/vector domain leaves."""

    ROPE_SISO = "_triton_rope_siso"
    SPLIT_QKV_MROPE = "split_qkv_rmsnorm_mrope_kernel"
    FUSED_GDN_GATING = "fused_gdn_gating_kernel"
    FUSED_GDN_PREPARE = "fused_gdn_prepare_kernel"
    L2NORM = "l2norm_fwd_kernel2_loop"
    LAYER_NORM_GATED = "_layer_norm_fwd_1pass_kernel_npu"


TritonProfileKernel: TypeAlias = TritonKernel | TritonExtendedKernel
_PROFILE_KERNEL_LOOKUP: Final[Mapping[str, TritonProfileKernel]] = MappingProxyType({
    **{member.value: member for member in TritonExtendedKernel},
    **{member.value: member for member in TritonKernel},
})


VECTOR_TRITON_KERNELS: Final[frozenset[TritonKernel]] = frozenset({
    TritonKernel.NGRAM_SCAN,
    TritonKernel.NGRAM_FINALIZE,
    TritonKernel.SELECTOR_WALK,
    TritonKernel.UPDATE_COMPUTED_TOKENS,
    TritonKernel.PACK_PROMPT_MASK,
    TritonKernel.BINCOUNT,
    TritonKernel.PENALTIES,
})
ROTARY_TRITON_KERNELS: Final[frozenset[TritonKernel]] = frozenset({
    TritonKernel.ROPE,
    TritonKernel.SPLIT_QKV,
    TritonKernel.SPLIT_QKV_SIMT,
})
MOE_ROUTING_TRITON_KERNELS: Final[frozenset[TritonKernel]] = frozenset({
    TritonKernel.MAP_EXPERTS,
    TritonKernel.RECORD_EXPERT_TOKENS,
})
ATTENTION_TRITON_KERNELS: Final[frozenset[TritonKernel]] = frozenset({
    TritonKernel.FUSED_MERGE,
    TritonKernel.DCP_LOCAL_SEQ_LENS,
    TritonKernel.PACK_T1_PEER,
    TritonKernel.PACK_TOKEN_PEER,
    TritonKernel.PACK_TOKEN_PEER_TILED,
})
RECURRENT_TRITON_KERNELS: Final[frozenset[TritonKernel]] = frozenset({
    TritonKernel.WRITE_OUTPUT,
    TritonKernel.PREPARE_GDN,
    TritonKernel.SPLIT_QKVZBA,
})
ALL_TRITON_IMPLEMENTATION_IDS: Final[frozenset[str]] = frozenset(kernel.value for kernel in TritonKernel)

_TRITON_DOMAIN_PARTITIONS: Final[tuple[frozenset[TritonKernel], ...]] = (
    VECTOR_TRITON_KERNELS,
    ROTARY_TRITON_KERNELS,
    MOE_ROUTING_TRITON_KERNELS,
    ATTENTION_TRITON_KERNELS,
    RECURRENT_TRITON_KERNELS,
)
if (
    frozenset[TritonKernel]().union(*_TRITON_DOMAIN_PARTITIONS) != frozenset(TritonKernel)
    or sum(len(partition) for partition in _TRITON_DOMAIN_PARTITIONS) != len(TritonKernel)
):
    raise ValueError("triton_domain_kernel_partition_invalid")


@dataclass(frozen=True, slots=True)
class RopeGeometry:
    tokens: int
    query_heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    element_bytes: int = 2
    coefficient_bytes: int = 2
    include_qk_clone: bool = False
    clone_query: bool = False
    clone_key: bool = False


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
    from_stats: bool = False


@dataclass(frozen=True, slots=True)
class GdnPrepareGeometry:
    requests: int
    tokens_per_request: int
    query_row_bytes: int
    state_slots_per_request: int
    index_bytes: Literal[4, 8] = 4
    query_copies: int = 1


@dataclass(frozen=True, slots=True)
class GdnGatingGeometry:
    """Geometry for `fused_gdn_gating_kernel` (BLK_BATCHES=64, BLK_HEADS=8)."""

    batch: int
    num_heads: int
    element_bytes: int = 2
    beta_output_bytes: int = 2
    aiv_count: int = 0


@dataclass(frozen=True, slots=True)
class FusedGdnPrepareGeometry:
    """Geometry for `fused_gdn_prepare_kernel` (QKV/B/A split + core_attn_out zero-fill)."""

    tokens: int
    qkv_width: int
    core_width: int
    num_v_heads: int
    element_bytes: int = 2
    ba_element_bytes: int = 2


@dataclass(frozen=True, slots=True)
class L2NormGeometry:
    """Geometry for `l2norm_fwd_kernel2_loop` (MBLOCK=69)."""

    rows: int
    width: int
    element_bytes: int = 2
    output_bytes: int = 2
    aiv_count: int = 0


@dataclass(frozen=True, slots=True)
class GatedLayerNormGeometry:
    """Geometry for `_layer_norm_fwd_1pass_kernel_npu` (BLOCK_M=64, grid=(ceil(M/64), ngroups))."""

    rows: int
    width: int
    group_size: int = 0
    element_bytes: int = 2
    output_bytes: int = 2
    weight_bytes: int = 2
    has_z: bool = True
    has_bias: bool = False
    is_rms_norm: bool = True
    activation: Literal["swish", "sigmoid"] = "swish"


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
    output_bytes: int = _FP32_BYTES
    lse_stride_bytes: int = 0


@dataclass(frozen=True, slots=True)
class PenaltyGeometry:
    rows: int
    vocab_size: int
    logit_bytes: int = 4
    vocab_tile: int = _PENALTIES_VOCAB_BLOCK_SIZE


TritonProfileGeometry: TypeAlias = (
    RopeGeometry | TileGeometry | NgramGeometry | TreeWalkGeometry | OutputGeometry
    | GdnPrepareGeometry | GdnGatingGeometry | FusedGdnPrepareGeometry | L2NormGeometry
    | GatedLayerNormGeometry | PackedQkvzbaGeometry | MergeGeometry | PenaltyGeometry
)


@dataclass(frozen=True, slots=True)
class TritonKernelProfile:
    """An identified Triton kernel with launch work resolved for a specific tensor shape."""

    kernel: TritonProfileKernel
    program: TritonProgramSpec


def _resolve_profile_kernel(kernel: TritonProfileKernel | str) -> TritonProfileKernel:
    if isinstance(kernel, (TritonKernel, TritonExtendedKernel)):
        return kernel
    if kernel in _PROFILE_KERNEL_LOOKUP:
        return _PROFILE_KERNEL_LOOKUP[kernel]
    raise ModelingError(f"triton_profile_unsupported:{kernel}")


def _tiled(kernel: TritonProfileKernel, elements: int, block: int,
           build: Callable[[int, bool], TritonProgramWork]) -> TritonProgramSpec:
    if elements < 0 or block <= 0:
        raise ModelingError("triton_invalid_tiling")
    full, tail = divmod(elements, block)
    if not elements:
        return TritonProgramSpec(kernel, 0, TritonProgramWork())
    if not full:
        return TritonProgramSpec(kernel, 1, build(tail, True))
    return TritonProgramSpec(kernel, full + bool(tail), build(block, False),
                             tail_work=Slot.of(build(tail, True)) if tail else EMPTY_SLOT)


def _rope(kernel: TritonProfileKernel, g: RopeGeometry) -> TritonProgramSpec:
    is_plain_rope = kernel in (TritonKernel.ROPE, TritonExtendedKernel.ROPE_SISO)
    if (g.tokens < 0
            or min(g.query_heads, g.head_dim, g.rotary_dim, g.element_bytes, g.coefficient_bytes) <= 0
            or g.kv_heads < 0 or (not g.kv_heads and not is_plain_rope)
            or g.rotary_dim > g.head_dim or g.rotary_dim % 2):
        raise ModelingError("triton_invalid_rotary_geometry")
    if g.tokens == 0:
        return TritonProgramSpec(kernel, 0, TritonProgramWork())
    heads = g.query_heads + g.kv_heads
    coeff = g.rotary_dim * g.coefficient_bytes  # Sine and cosine each hold rotary_dim/2 elements.
    if is_plain_rope:
        # ERR-6: vllm_ascend/ops/triton/rope.py:593,681 launches strictly
        # token-parallel `grid = (min(num_tokens, aiv_count),)` and loops heads
        # inside each AIV using 4-pass 2D strided NeoX half-head loads/stores.
        half_bytes = (g.rotary_dim // _ROPE_HALF_DIVISOR) * g.element_bytes
        head_stride = g.head_dim * g.element_bytes
        if kernel == TritonExtendedKernel.ROPE_SISO or not g.kv_heads:
            qk_half = TritonTransfer(heads, half_bytes, "strided", stride_bytes=head_stride)
            reads: tuple[TritonTransfer, ...] = (qk_half, qk_half)
            writes: tuple[TritonTransfer, ...] = (qk_half, qk_half)
        else:
            q_half = TritonTransfer(g.query_heads, half_bytes, "strided", stride_bytes=head_stride)
            k_half = TritonTransfer(g.kv_heads, half_bytes, "strided", stride_bytes=head_stride)
            reads = (q_half, q_half, k_half, k_half)
            writes = (q_half, q_half, k_half, k_half)
        do_clone_q = (g.include_qk_clone or g.clone_query) and kernel == TritonKernel.ROPE
        do_clone_k = (g.include_qk_clone or g.clone_key) and kernel == TritonKernel.ROPE and bool(g.kv_heads)
        if do_clone_q or do_clone_k:
            # Class B-2 (ASCEND_NIGHTLY rotary_embedding.py:279-283): pre-kernel
            # contiguous Q/K clone copies the full head_dim before in-place RoPE.
            # Payloads <= 400_000 B run CopyNpuToNpu D2D DMA without an AICore TensorMove.
            clones: list[TritonTransfer] = []
            if do_clone_q:
                clones.append(TritonTransfer(1, g.query_heads * head_stride))
            if do_clone_k:
                clones.append(TritonTransfer(1, g.kv_heads * head_stride))
            reads = (*clones, *reads)
            writes = (*clones, *writes)
        casts = _ROPE_CAST_OPS_PER_DIM if g.element_bytes != _FP32_BYTES else 0
        vector_ops = heads * ((_ROPE_VECTOR_OPS_PER_DIM + casts) * g.rotary_dim + g.rotary_dim // _ROPE_HALF_DIVISOR)
        head_tile = min(heads, _ROPE_DEFAULT_HEAD_TILE)
        ub_live = head_tile * g.rotary_dim * _FP32_BYTES * _ROPE_FP32_LIVE_PLANES + g.rotary_dim * _FP32_BYTES
        return TritonProgramSpec(kernel, g.tokens, TritonProgramWork(
            reads=reads, writes=writes, vector_ops=vector_ops,
            ub_working_bytes=ub_live, vector_precision=Slot.of(DTypeCode.FP32),
        ), shared_read=Slot.of(TritonSharedRead(coeff, 1)))

    # split_qkv_rmsnorm_rope_kernel, split_qkv_rmsnorm_rope_simt_kernel, and
    # split_qkv_rmsnorm_mrope_kernel all compile as pure SIMD AIV kernels
    # (only precompute_rope_cos_sin_kernel sets force_simt_only=True).
    qkv = (g.query_heads + 2 * g.kv_heads) * g.head_dim * g.element_bytes
    weights = TritonTransfer(_SPLIT_QKV_WEIGHT_ROWS, g.head_dim * g.element_bytes)
    outputs = tuple(TritonTransfer(1, count * g.head_dim * g.element_bytes)
                    for count in (g.query_heads, g.kv_heads, g.kv_heads))
    normalized = heads * g.head_dim
    # Square, scale, weight multiply, reductions, rsqrt, and rotary multiply/add.
    alu = _SPLIT_QKV_NORM_ALU_OPS * normalized + _SPLIT_QKV_ROTARY_ALU_OPS * heads * g.rotary_dim
    reductions = heads * (g.head_dim - 1)
    live = qkv + normalized * _FP32_BYTES + weights.rows * weights.row_bytes + coeff
    return TritonProgramSpec(kernel, g.tokens, TritonProgramWork(
        reads=(TritonTransfer(1, qkv), weights), writes=outputs, vector_ops=alu,
        reduction_ops=reductions, sfu_ops=heads, simt_instructions=0,
        ub_working_bytes=max(SPLIT_QKV_UB_BYTES - qkv, live), buffered_bytes=qkv,
        vector_precision=Slot.of(DTypeCode.FP32),
    ), buffers=2, shared_read=Slot.of(TritonSharedRead(coeff, 1)))


def _gdn_gating(g: GdnGatingGeometry) -> TritonProgramSpec:
    if g.batch < 0 or min(g.num_heads, g.element_bytes, g.beta_output_bytes) <= 0 or g.aiv_count < 0:
        raise ModelingError("triton_invalid_gdn_gating_geometry")
    if g.batch == 0:
        return TritonProgramSpec(TritonExtendedKernel.FUSED_GDN_GATING, 0, TritonProgramWork())
    if g.aiv_count > 0:
        row_per_core = _ceil_div(g.batch, g.aiv_count)
        row_iter = _ceil_div(row_per_core, _GDN_GATING_BLK_BATCHES)
    else:
        row_iter = 1
    # fused_gdn_gating.py:34,76-77 steps pid by ROW_ITER * BLK_BATCHES (64),
    # collapsing batch <= 64 onto a single active AIV core.
    stride = row_iter * _GDN_GATING_BLK_BATCHES

    def build(rows: int, masked: bool) -> TritonProgramWork:
        n = rows * g.num_heads
        a_bytes = n * g.element_bytes
        param_bytes = g.num_heads * _FP32_BYTES
        casts = n * (2 * int(g.element_bytes < _FP32_BYTES) + int(g.beta_output_bytes < _FP32_BYTES))
        tile_rows = min(rows, _GDN_GATING_BLK_BATCHES)
        tile_heads = min(g.num_heads, _GDN_GATING_BLK_HEADS)
        ub = (
            tile_rows * tile_heads * (2 * g.element_bytes + _GDN_GATING_LIVE_FP32_PLANES * _FP32_BYTES)
            + 2 * tile_heads * _FP32_BYTES
        )
        return TritonProgramWork(
            reads=(
                TritonTransfer(1, a_bytes, masked=masked),
                TritonTransfer(1, a_bytes, masked=masked),
                TritonTransfer(1, param_bytes),
                TritonTransfer(1, param_bytes),
            ),
            writes=(
                TritonTransfer(1, n * _FP32_BYTES, masked=masked),
                TritonTransfer(1, n * g.beta_output_bytes, masked=masked),
            ),
            vector_ops=_GDN_GATING_ALU_OPS_PER_ELEM * n + casts,
            sfu_ops=_GDN_GATING_SFU_OPS_PER_ELEM * n + row_iter * g.num_heads,
            ub_working_bytes=ub,
            vector_precision=Slot.of(DTypeCode.FP32),
        )

    return _tiled(TritonExtendedKernel.FUSED_GDN_GATING, g.batch, stride, build)


def _fused_gdn_prepare(g: FusedGdnPrepareGeometry) -> TritonProgramSpec:
    if (
        g.tokens < 0
        or min(g.qkv_width, g.core_width, g.num_v_heads, g.element_bytes, g.ba_element_bytes) <= 0
    ):
        raise ModelingError("triton_invalid_fused_gdn_prepare_geometry")
    if g.tokens == 0:
        return TritonProgramSpec(TritonExtendedKernel.FUSED_GDN_PREPARE, 0, TritonProgramWork())
    tile_width = max(g.qkv_width, g.core_width)
    if tile_width <= _FUSED_GDN_PREPARE_MAX_FULL_ROW_WIDTH and g.element_bytes == 2:
        block_rows = (
            1
            if g.tokens < _FUSED_GDN_PREPARE_MIN_MULTI_ROW_TOKENS
            or (tile_width <= _FUSED_GDN_PREPARE_BLOCK_SIZE and g.tokens < _FUSED_GDN_PREPARE_NARROW_MULTI_ROW_TOKENS)
            else 2
        )
        if g.tokens >= _FUSED_GDN_PREPARE_LONG_PREFILL_TOKENS and tile_width <= _FUSED_GDN_PREPARE_LONG_PREFILL_WIDTH:
            block_rows = _FUSED_GDN_PREPARE_LONG_PREFILL_BLOCK_ROWS
        block_cols = _next_power_of_2(tile_width)
    else:
        block_rows, block_cols = 1, _FUSED_GDN_PREPARE_BLOCK_SIZE
    row_blocks = _ceil_div(g.tokens, block_rows)
    col_blocks = _ceil_div(tile_width, block_cols)
    grid_programs = row_blocks * col_blocks
    block_core = min(block_cols, _next_power_of_2(g.core_width))
    block_heads = _next_power_of_2(g.num_v_heads)
    qkvz_stride = (g.qkv_width + g.core_width) * g.element_bytes
    ba_stride = 2 * g.num_v_heads * g.ba_element_bytes
    qkv_chunk = _ceil_div(g.qkv_width, col_blocks) * g.element_bytes
    core_chunk = _ceil_div(g.core_width, col_blocks) * g.element_bytes
    ba_bytes = g.num_v_heads * g.ba_element_bytes

    def build(valid_rows: int, masked: bool) -> TritonProgramWork:
        qkv_read = (
            TritonTransfer(valid_rows, qkv_chunk, "strided", stride_bytes=qkvz_stride, masked=masked)
            if valid_rows > 1 else TritonTransfer(1, qkv_chunk, masked=masked)
        )
        qkv_write = (
            TritonTransfer(valid_rows, qkv_chunk, "strided", stride_bytes=g.qkv_width * g.element_bytes, masked=masked)
            if col_blocks > 1 and valid_rows > 1 else TritonTransfer(valid_rows, qkv_chunk, masked=masked)
        )
        core_write = (
            TritonTransfer(valid_rows, core_chunk, "strided", stride_bytes=g.core_width * g.element_bytes, masked=masked)
            if col_blocks > 1 and valid_rows > 1 else TritonTransfer(valid_rows, core_chunk, masked=masked)
        )
        ba_read_chunk = _ceil_div(ba_bytes, col_blocks)
        ba_read = (
            TritonTransfer(valid_rows, ba_read_chunk, "strided", stride_bytes=ba_stride, masked=masked)
            if valid_rows > 1 else TritonTransfer(1, ba_read_chunk, masked=masked)
        )
        ba_write = TritonTransfer(valid_rows, ba_read_chunk, masked=masked)
        ub = block_rows * (
            block_cols * g.element_bytes + block_core * g.element_bytes + 2 * block_heads * g.ba_element_bytes
        )
        return TritonProgramWork(
            reads=(qkv_read, ba_read, ba_read),
            writes=(qkv_write, core_write, ba_write, ba_write),
            scalar_ops=_FUSED_GDN_PREPARE_SCALAR_OPS + valid_rows,
            ub_working_bytes=ub,
        )

    full_rows, tail_rows = divmod(g.tokens, block_rows)
    if tail_rows == 0:
        return TritonProgramSpec(TritonExtendedKernel.FUSED_GDN_PREPARE, grid_programs, build(block_rows, False))
    if row_blocks == 1:
        return TritonProgramSpec(TritonExtendedKernel.FUSED_GDN_PREPARE, grid_programs, build(tail_rows, True))
    if col_blocks == 1:
        return TritonProgramSpec(
            TritonExtendedKernel.FUSED_GDN_PREPARE, grid_programs, build(block_rows, False),
            tail_work=Slot.of(build(tail_rows, True)),
        )
    return TritonProgramSpec(
        TritonExtendedKernel.FUSED_GDN_PREPARE, grid_programs, build(_ceil_div(g.tokens, row_blocks), True),
    )


def _l2norm(g: L2NormGeometry) -> TritonProgramSpec:
    if g.rows < 0 or min(g.width, g.element_bytes, g.output_bytes) <= 0 or g.aiv_count < 0:
        raise ModelingError("triton_invalid_l2norm_geometry")
    if g.rows == 0:
        return TritonProgramSpec(TritonExtendedKernel.L2NORM, 0, TritonProgramWork())
    if g.aiv_count > 0:
        main_bs = _ceil_div(g.rows, g.aiv_count)
        num_sub_blocks = _ceil_div(main_bs, _L2NORM_MBLOCK)
    else:
        num_sub_blocks = 1
    # fla/l2norm.py:19,50-55 steps pid by NUM_CHUNKS * MBLOCK (69),
    # collapsing rows <= 69 onto a single active AIV core.
    stride = num_sub_blocks * _L2NORM_MBLOCK

    def build(rows: int, masked: bool) -> TritonProgramWork:
        n = rows * g.width
        casts = n * (int(g.element_bytes < _FP32_BYTES) + int(g.output_bytes < _FP32_BYTES))
        tile_rows = min(rows, _L2NORM_MBLOCK)
        ub = tile_rows * g.width * (2 * _FP32_BYTES + g.element_bytes + g.output_bytes) + tile_rows * _FP32_BYTES
        return TritonProgramWork(
            reads=(TritonTransfer(rows, g.width * g.element_bytes, masked=masked),),
            writes=(TritonTransfer(rows, g.width * g.output_bytes, masked=masked),),
            vector_ops=_L2NORM_ALU_OPS_PER_ELEM * n + rows + casts,
            reduction_ops=rows * max(0, g.width - 1),
            sfu_ops=rows,
            ub_working_bytes=ub,
            vector_precision=Slot.of(DTypeCode.FP32),
        )

    return _tiled(TritonExtendedKernel.L2NORM, g.rows, stride, build)


def _layer_norm_gated(g: GatedLayerNormGeometry) -> TritonProgramSpec:
    if g.rows < 0 or min(g.width, g.element_bytes, g.output_bytes, g.weight_bytes) <= 0 or g.group_size < 0:
        raise ModelingError("triton_invalid_gated_layernorm_geometry")
    group_dim = g.group_size or g.width
    if g.width % group_dim != 0:
        raise ModelingError("triton_invalid_gated_layernorm_group_size")
    if g.rows == 0:
        return TritonProgramSpec(TritonExtendedKernel.LAYER_NORM_GATED, 0, TritonProgramWork())
    ngroups = g.width // group_dim
    block_m = _GATED_LAYERNORM_BLOCK_M
    block_n = _next_power_of_2(group_dim)
    m_blocks = _ceil_div(g.rows, block_m)
    # layernorm_gated.py:163-166 launches grid = (ceil(M / 64), ngroups),
    # capping active programs at ngroups whenever M <= 64.
    grid_programs = m_blocks * ngroups
    row_stride_x = g.width * g.element_bytes
    row_stride_y = g.width * g.output_bytes
    group_x_bytes = group_dim * g.element_bytes
    group_y_bytes = group_dim * g.output_bytes

    def build(valid_rows: int, masked: bool) -> TritonProgramWork:
        x_read = (
            TritonTransfer(valid_rows, group_x_bytes, "strided", stride_bytes=row_stride_x, masked=masked)
            if ngroups > 1 else TritonTransfer(valid_rows, group_x_bytes, masked=masked)
        )
        y_write = (
            TritonTransfer(valid_rows, group_y_bytes, "strided", stride_bytes=row_stride_y, masked=masked)
            if ngroups > 1 else TritonTransfer(valid_rows, group_y_bytes, masked=masked)
        )
        reads: list[TritonTransfer] = [x_read, TritonTransfer(1, group_dim * g.weight_bytes)]
        if g.has_bias:
            reads.append(TritonTransfer(1, group_dim * g.weight_bytes))
        if g.has_z:
            reads.append(x_read)
        rstd_write = TritonTransfer(valid_rows, _FP32_BYTES, masked=masked)
        writes: list[TritonTransfer] = [y_write, rstd_write]
        if not g.is_rms_norm:
            writes.append(TritonTransfer(valid_rows, _FP32_BYTES, masked=masked))
        padded_elems = block_m * block_n
        alu = _GATED_LAYERNORM_RMS_ALU_OPS * padded_elems + 2 * block_m
        reductions = block_m * max(0, block_n - 1)
        sfu = block_m
        if not g.is_rms_norm:
            alu += _GATED_LAYERNORM_MEAN_ALU_OPS * padded_elems + block_m
            reductions += block_m * max(0, block_n - 1)
        if g.has_bias:
            alu += padded_elems
        if g.has_z:
            sfu += padded_elems
            alu += (_GATED_LAYERNORM_SWISH_ALU_OPS if g.activation == _Activation.SWISH.value else 1) * padded_elems
        casts = padded_elems * (
            int(g.element_bytes < _FP32_BYTES)
            + int(g.has_z and g.element_bytes < _FP32_BYTES)
            + int(g.output_bytes < _FP32_BYTES)
        )
        ub = (
            block_m * block_n * _FP32_BYTES * (2 + int(g.has_z))
            + block_n * _FP32_BYTES * (1 + int(g.has_bias))
            + block_m * _FP32_BYTES * (1 + int(not g.is_rms_norm))
        )
        return TritonProgramWork(
            reads=tuple(reads), writes=tuple(writes),
            vector_ops=alu + casts, reduction_ops=reductions, sfu_ops=sfu,
            ub_working_bytes=ub, vector_precision=Slot.of(DTypeCode.FP32),
        )

    full_m, tail_m = divmod(g.rows, block_m)
    if tail_m == 0:
        return TritonProgramSpec(TritonExtendedKernel.LAYER_NORM_GATED, grid_programs, build(block_m, False))
    if m_blocks == 1:
        return TritonProgramSpec(TritonExtendedKernel.LAYER_NORM_GATED, grid_programs, build(tail_m, True))
    if ngroups == 1:
        return TritonProgramSpec(
            TritonExtendedKernel.LAYER_NORM_GATED, grid_programs, build(block_m, False),
            tail_work=Slot.of(build(tail_m, True)),
        )
    avg_rows = _ceil_div(g.rows, m_blocks)
    return TritonProgramSpec(TritonExtendedKernel.LAYER_NORM_GATED, grid_programs, build(avg_rows, True))


def _indexed(kernel: TritonProfileKernel, g: TileGeometry) -> TritonProgramSpec:
    index_bytes: Literal[4, 8] = g.index_bytes or (_INDEX64_BYTES if kernel == TritonKernel.RECORD_EXPERT_TOKENS else _WORD_BYTES)

    def build(count: int, masked: bool) -> TritonProgramWork:
        indices = TritonTransfer(count, index_bytes, masked=masked)
        if kernel == TritonKernel.MAP_EXPERTS:
            return TritonProgramWork(
                reads=(indices, TritonTransfer(count, _WORD_BYTES, "indirect", index_bytes=index_bytes, masked=masked)),
                writes=(TritonTransfer(count, _WORD_BYTES),), vector_ops=count,
                ub_working_bytes=count * (index_bytes + 2 * _WORD_BYTES),
            )
        if kernel == TritonKernel.RECORD_EXPERT_TOKENS:
            # eplb.py:149-176 performs contiguous loads and contiguous store without atomics.
            loads = TritonTransfer(count, _WORD_BYTES, masked=masked)
            return TritonProgramWork(
                reads=(indices, loads), writes=(loads,), vector_ops=2 * count,
                ub_working_bytes=count * (index_bytes + 2 * _WORD_BYTES),
            )
        if kernel == TritonKernel.BINCOUNT:
            # penalties.py:174-216 reads all_token_ids contiguously without pre-reading
            # output_bin_counts; prompt flags use indirect byte stores and bin counts
            # lower through P04 atomic_rmw (1x logical payload).
            prompt_flags = TritonTransfer(count, 1, "indirect", index_bytes=index_bytes, masked=True)
            return TritonProgramWork(
                reads=(indices,), writes=(prompt_flags,), vector_ops=count,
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
            # penalties.py:249-256 reads 32 contiguous flag bytes per packed uint32 word.
            flags = TritonTransfer(count, _PACK_MASK_FLAG_BYTES, masked=masked)
            return TritonProgramWork(
                reads=(TritonTransfer(1, index_bytes), flags),
                writes=(TritonTransfer(count, _WORD_BYTES, masked=masked),),
                vector_ops=_PACK_MASK_VECTOR_OPS_PER_WORD * count,
                reduction_ops=_PACK_MASK_REDUCE_OPS_PER_WORD * count,
                ub_working_bytes=count * (_PACK_MASK_FLAG_BYTES + _WORD_BYTES) + index_bytes,
            )
        lengths = TritonTransfer(count, _WORD_BYTES, masked=masked)
        # Divide into full chunks, distribute chunks to ranks, clip the remainder.
        return TritonProgramWork(reads=(lengths,), writes=(lengths,), vector_ops=_PACK_MASK_REDUCE_OPS_PER_WORD * count,
                                 ub_working_bytes=2 * count * _WORD_BYTES)

    return _tiled(kernel, g.elements, g.block_size, build)


def _ngram(kernel: TritonProfileKernel, g: NgramGeometry) -> TritonProgramSpec:
    if min(g.ngram_size, g.draft_tokens, g.scan_tile, g.token_bytes) <= 0 or g.history_tokens < 0:
        raise ModelingError("triton_invalid_ngram_geometry")
    candidates = max(0, g.history_tokens - g.ngram_size)
    scalars = TritonTransfer(_PENALTIES_SCALAR_PARAMS, _WORD_BYTES)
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
            ub_working_bytes=(tokens + g.draft_tokens) * g.token_bytes + _PENALTIES_SCALAR_PARAMS * _WORD_BYTES,
        )
    else:
        work = TritonProgramWork(reads=(scalars,), writes=(TritonTransfer(1, _WORD_BYTES),),
                                 scalar_ops=1, ub_working_bytes=_FP32_BYTES * _WORD_BYTES)
    return TritonProgramSpec(kernel, g.requests, work)


# Temperature scale, Gumbel addition, NaN comparison and masked choice.
_SELECTOR_PROBABILISTIC_VECTOR_OPS: Final[int] = 4
_SELECTOR_GREEDY_VECTOR_OPS: Final[int] = 2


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
            scalar_ops=g.index_bytes // _WORD_BYTES, ub_working_bytes=rows * g.row_bytes + 2 * g.index_bytes,
        )

    return _tiled(TritonKernel.WRITE_OUTPUT, g.rows, g.rows_per_program, build)


_GDN_PREPARE_COUNTERS: Final[int] = 6
_GDN_PREPARE_SLOT_OPS: Final[int] = 3


def _gdn_prepare(g: GdnPrepareGeometry) -> TritonProgramSpec:
    if g.query_copies < 0:
        raise ModelingError("triton_invalid_gdn_query_copies")
    query = TritonTransfer(g.tokens_per_request, g.query_row_bytes)
    slots = TritonTransfer(g.state_slots_per_request, g.index_bytes, "indirect", index_bytes=g.index_bytes)
    # State/conv indices, sequence masks and length/token counters.
    state = TritonTransfer(g.state_slots_per_request, 2 * _WORD_BYTES)
    per_token = TritonTransfer(g.tokens_per_request, _WORD_BYTES)
    counters = TritonTransfer(_GDN_PREPARE_COUNTERS, _WORD_BYTES)
    return TritonProgramSpec(TritonKernel.PREPARE_GDN, g.requests, TritonProgramWork(
        reads=(slots, TritonTransfer(1, 2 * _WORD_BYTES), query),
        writes=(state, per_token, counters, *((query,) * g.query_copies)),
        vector_ops=_GDN_PREPARE_SLOT_OPS * g.state_slots_per_request + 2 * g.tokens_per_request,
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
    if min(g.rows, g.width, g.splits, g.input_bytes, g.output_bytes) <= 0 or g.lse_stride_bytes < 0:
        raise ModelingError("triton_invalid_merge_geometry")
    # sfa_dcp_merge.py:49-53,86-99:
    # - 4B LSE reads are strided by rank across (ranks, tokens, heads) rows,
    #   amplifying each rank's 4B load to a full L2 sector / HBM burst.
    # - Output tensor is always allocated and stored in FP32 (4 B/elem).
    block_d = min(_next_power_of_2(g.width), _FUSED_MERGE_MAX_BLOCK_D)
    dim_tiles = _ceil_div(g.width, block_d)
    total_tiles = g.rows * dim_tiles
    tile_width = min(g.width, block_d)
    output_elem_bytes = max(g.output_bytes, _FP32_BYTES)
    partial_row_bytes = tile_width * g.input_bytes
    partial_stride_bytes = g.rows * g.width * g.input_bytes
    partial = (
        TritonTransfer(g.splits, partial_row_bytes, "strided", stride_bytes=partial_stride_bytes)
        if g.splits > 1 and partial_stride_bytes > partial_row_bytes
        else TritonTransfer(g.splits, partial_row_bytes)
    )
    lse_stride = g.lse_stride_bytes or g.rows * _FP32_BYTES
    lse = (
        TritonTransfer(g.splits, _FP32_BYTES, "strided", stride_bytes=lse_stride)
        if g.splits > 1 and lse_stride > _FP32_BYTES
        else TritonTransfer(g.splits, _FP32_BYTES)
    )
    # Per incoming split: max, two relative exponentials, weighted sum and
    # normalization update. The running vector and LSE state are FP32.
    updates = g.splits - 1
    live = 2 * (tile_width * _FP32_BYTES + _FP32_BYTES)
    return TritonProgramSpec(TritonKernel.FUSED_MERGE, total_tiles, TritonProgramWork(
        reads=(partial, lse), writes=(TritonTransfer(1, tile_width * output_elem_bytes),),
        vector_ops=updates * (_MERGE_ELEM_OPS * tile_width + _MERGE_LSE_OPS) + (tile_width if updates else 0),
        reduction_ops=updates, sfu_ops=2 * updates + bool(updates),
        ub_working_bytes=live + partial.row_bytes + lse.row_bytes,
        buffered_bytes=partial.row_bytes + lse.row_bytes, vector_precision=Slot.of(DTypeCode.FP32),
    ), buffers=2)


def _pack_peer(kernel: TritonKernel, g: OutputGeometry) -> TritonProgramSpec:
    def build(count: int, masked: bool) -> TritonProgramWork:
        # FROM_STATS forms max + log(sum) per token and head. A caller
        # supplying an LSE needs only a bitwise copy of its FP32 word.
        statistics = (TritonTransfer(count, _FP32_BYTES, masked=masked),) * (2 if g.from_stats else 1)
        return TritonProgramWork(
            reads=(TritonTransfer(count, g.row_bytes), *statistics),
            writes=(TritonTransfer(count, g.row_bytes + _FP32_BYTES),),
            vector_ops=count if g.from_stats else 0,
            sfu_ops=count if g.from_stats else 0,
            ub_working_bytes=count * (g.row_bytes + len(statistics) * _FP32_BYTES),
        )

    return _tiled(kernel, g.rows, g.rows_per_program, build)


def _penalties(g: PenaltyGeometry) -> TritonProgramSpec:
    if g.rows < 0 or min(g.vocab_size, g.vocab_tile, g.logit_bytes) <= 0:
        raise ModelingError("triton_invalid_penalty_vocabulary")
    if g.rows == 0:
        return TritonProgramSpec(TritonKernel.PENALTIES, 0, TritonProgramWork())
    # penalties.py:32,148-152 flattens (token, vocab_block) into
    # total_tiles = T * ceil(V / 4096) tiles scheduled across up to aiv_count cores.
    blocks_per_row = _ceil_div(g.vocab_size, g.vocab_tile)
    total_tiles = g.rows * blocks_per_row
    ub_cols = min(g.vocab_size, g.vocab_tile)
    ub_bytes = (
        ub_cols * (2 * g.logit_bytes + _WORD_BYTES)
        + _ceil_div(ub_cols, _PENALTIES_BITS_PER_WORD) * _WORD_BYTES
        + _PENALTIES_SCALAR_PARAMS * _FP32_BYTES
    )

    def build(cols: int, masked: bool) -> TritonProgramWork:
        logits = TritonTransfer(1, cols * g.logit_bytes, masked=masked)
        words = _ceil_div(cols, _PENALTIES_BITS_PER_WORD)
        return TritonProgramWork(
            reads=(
                logits,
                TritonTransfer(1, cols * _WORD_BYTES, masked=masked),
                TritonTransfer(1, words * _WORD_BYTES, masked=masked),
                TritonTransfer(1, _PENALTIES_SCALAR_PARAMS * _FP32_BYTES, "indirect", index_bytes=_WORD_BYTES),
            ),
            writes=(logits,),
            vector_ops=_PENALTIES_ALU_OPS_PER_ELEM * cols,
            ub_working_bytes=ub_bytes,
            vector_precision=Slot.of(DTypeCode.FP32),
        )

    rem = g.vocab_size % g.vocab_tile
    if rem == 0:
        return TritonProgramSpec(TritonKernel.PENALTIES, total_tiles, build(g.vocab_tile, False))
    if g.rows == 1 and blocks_per_row > 1:
        return TritonProgramSpec(
            TritonKernel.PENALTIES, total_tiles, build(g.vocab_tile, False),
            tail_work=Slot.of(build(rem, True)),
        )
    if blocks_per_row == 1:
        return TritonProgramSpec(TritonKernel.PENALTIES, total_tiles, build(g.vocab_size, True))
    return TritonProgramSpec(TritonKernel.PENALTIES, total_tiles, build(_ceil_div(g.vocab_size, blocks_per_row), True))


def profile_triton_kernel(kernel: TritonProfileKernel | str, geometry: TritonProfileGeometry) -> TritonKernelProfile:
    """Resolve a canonical Triton kernel without a timing or fallback profile."""
    resolved = _resolve_profile_kernel(kernel)
    match resolved, geometry:
        case (
            TritonKernel.ROPE | TritonKernel.SPLIT_QKV | TritonKernel.SPLIT_QKV_SIMT
            | TritonExtendedKernel.ROPE_SISO | TritonExtendedKernel.SPLIT_QKV_MROPE
        ), RopeGeometry():
            program = _rope(resolved, geometry)
        case (TritonKernel.MAP_EXPERTS | TritonKernel.RECORD_EXPERT_TOKENS | TritonKernel.UPDATE_COMPUTED_TOKENS
              | TritonKernel.DCP_LOCAL_SEQ_LENS | TritonKernel.PACK_PROMPT_MASK | TritonKernel.BINCOUNT), TileGeometry():
            program = _indexed(resolved, geometry)
        case TritonKernel.NGRAM_SCAN | TritonKernel.NGRAM_FINALIZE, NgramGeometry():
            program = _ngram(resolved, geometry)
        case TritonKernel.SELECTOR_WALK, TreeWalkGeometry():
            program = _selector(geometry)
        case TritonKernel.WRITE_OUTPUT, OutputGeometry():
            program = _write_output(geometry)
        case TritonKernel.PREPARE_GDN, GdnPrepareGeometry():
            program = _gdn_prepare(geometry)
        case TritonExtendedKernel.FUSED_GDN_GATING, GdnGatingGeometry():
            program = _gdn_gating(geometry)
        case TritonExtendedKernel.FUSED_GDN_PREPARE, FusedGdnPrepareGeometry():
            program = _fused_gdn_prepare(geometry)
        case TritonExtendedKernel.L2NORM, L2NormGeometry():
            program = _l2norm(geometry)
        case TritonExtendedKernel.LAYER_NORM_GATED, GatedLayerNormGeometry():
            program = _layer_norm_gated(geometry)
        case TritonKernel.SPLIT_QKVZBA, PackedQkvzbaGeometry():
            program = _split_qkvzba(geometry)
        case TritonKernel.FUSED_MERGE, MergeGeometry():
            program = _merge(geometry)
        case TritonKernel.PACK_T1_PEER | TritonKernel.PACK_TOKEN_PEER | TritonKernel.PACK_TOKEN_PEER_TILED, OutputGeometry():
            program = _pack_peer(TritonKernel(resolved), geometry)
        case TritonKernel.PENALTIES, PenaltyGeometry():
            program = _penalties(geometry)
        case _:
            raise ModelingError(f"triton_profile_geometry_mismatch:{resolved}:{type(geometry).__name__}")
    return TritonKernelProfile(resolved, program)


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
    if layout.dtype in {DTypeCode.INT32.value, _UnsignedIndex.UINT32.value}:
        return _WORD_BYTES
    if layout.dtype in {DTypeCode.INT64.value, _UnsignedIndex.UINT64.value}:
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
    buffers: Slot[Literal[1, 2]] = EMPTY_SLOT
    aiv_count: int = 0
    group_size: int = 0


def _physical_geometry(
    kernel: TritonProfileKernel,
    op: PhysicalKernelOp,
    launch: TritonLaunchGeometry,
    *,
    stack: SealedStackState | None = None,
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

    if isinstance(kernel, TritonKernel) and kernel in _INDEXED_OUTPUTS:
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
        case (
            TritonKernel.ROPE | TritonKernel.SPLIT_QKV | TritonKernel.SPLIT_QKV_SIMT
            | TritonExtendedKernel.ROPE_SISO | TritonExtendedKernel.SPLIT_QKV_MROPE
        ):
            split = kernel not in (TritonKernel.ROPE, TritonExtendedKernel.ROPE_SISO)
            rotary_sem = semantics.rotary_dim if isinstance(semantics, RotaryPositionalSemantics) else 0
            include_clone = kernel == TritonKernel.ROPE and rope_requires_qk_clone(stack)
            if not split and "query" not in reads and ("qk" in reads or "x" in reads or "output" in writes):
                if "qk" in reads:
                    x = tensor("qk")
                    coefficient = tensor("cos_sin_cache") if "cos_sin_cache" in reads else tensor("cos")
                    rotary_width = rotary_sem or coefficient.logical_shape[-1]
                    coeff_bytes = _element_bytes(coefficient)
                elif "x" in reads:
                    x = tensor("x")
                    coefficient = tensor("r1")
                    rotary_width = rotary_sem or coefficient.logical_shape[-1]
                    coeff_bytes = _element_bytes(coefficient)
                else:
                    x = tensor("output", output=True)
                    rotary_width = rotary_sem
                    coeff_bytes = _element_bytes(x)
                head = x.logical_shape[-1]
                tokens = x.logical_shape[0]
                q_heads = prod(x.logical_shape[1:-1]) if len(x.logical_shape) >= _ROTARY_3D_RANK else 1
                rotary = positive("rotary_dim", launch.rotary_dim.value_or(rotary_width))
                return RopeGeometry(tokens, q_heads, 0, head, rotary, _element_bytes(x), coeff_bytes)
            q_role = "out_q" if split and "out_q" in writes else "query"
            k_role = "out_k" if split and "out_k" in writes else "key"
            q, k = tensor(q_role, output=split), tensor(k_role, output=split)
            if (len(q.logical_shape) < _ROTARY_3D_RANK or len(k.logical_shape) < _ROTARY_3D_RANK
                    or q.logical_shape[:-2] != k.logical_shape[:-2]
                    or q.logical_shape[-1] != k.logical_shape[-1] or q.dtype != k.dtype):
                raise ModelingError(f"triton_invalid_qk_geometry:{kernel}")
            q_heads, head = q.logical_shape[-2:]
            kv_heads = k.logical_shape[-2]
            coeff_role = "cos_sin" if split and "cos_sin" in reads else "cos_sin_cache"
            coefficient = tensor(coeff_role)
            rotary_width = rotary_sem or coefficient.logical_shape[-1]
            rotary = positive("rotary_dim", launch.rotary_dim.value_or(rotary_width))
            tokens = prod(q.logical_shape[:-2])
            nightly_packed = not split and "output" in writes and "query" not in writes and "key" not in writes
            if split:
                v_role = "out_v" if "out_v" in writes else "value"
                qkv_role = "in_qkv" if "in_qkv" in reads else "qkv"
                value, packed = tensor(v_role, output=True), tensor(qkv_role)
                if (value.logical_shape != k.logical_shape or value.dtype != q.dtype or packed.dtype != q.dtype
                        or prod(packed.logical_shape) != tokens * (q_heads + 2 * kv_heads) * head):
                    raise ModelingError(f"triton_invalid_packed_qkv_geometry:{kernel}")
            elif nightly_packed:
                # The FE combines the active rotary slices of Q and K.
                # The untouched tail remains in the cloned full-head buffers.
                result, positions = tensor("output", output=True), tensor("positions")
                if (rotary > head or result.physical_shape != (*q.physical_shape[:-2], q_heads + kv_heads, rotary)
                        or result.dtype != q.dtype or positions.logical_shape != (tokens,)
                        or coefficient.logical_shape[-1] != rotary):
                    raise ModelingError("triton_invalid_packed_rotary_geometry")
            elif any((layout.logical_shape, layout.dtype) != (out.logical_shape, out.dtype)
                     for layout, out in ((q, tensor("query", output=True)), (k, tensor("key", output=True)))):
                raise ModelingError("triton_invalid_inplace_rotary_geometry")
            elem_bytes = _element_bytes(q)
            def already_moved(role: Literal["query", "key"]) -> bool:
                if role not in reads:
                    return False
                layout = reads[role]
                return layout.affine_view.present and layout.affine_view.value.dense and layout.affine_version.present

            q_bytes = tokens * q_heads * head * elem_bytes
            k_bytes = tokens * kv_heads * head * elem_bytes
            clone_query = kernel == TritonKernel.ROPE and not already_moved("query") and (
                include_clone or (nightly_packed and 0 < q_bytes <= _D2D_COPY_LIMIT_BYTES)
            )
            clone_key = kernel == TritonKernel.ROPE and kv_heads > 0 and not already_moved("key") and (
                include_clone or (nightly_packed and 0 < k_bytes <= _D2D_COPY_LIMIT_BYTES)
            )
            return RopeGeometry(
                tokens, q_heads, kv_heads, head, rotary, elem_bytes, _element_bytes(coefficient),
                clone_query=clone_query, clone_key=clone_key,
            )
        case TritonExtendedKernel.FUSED_GDN_GATING:
            alpha = tensor("a")
            batch = prod(alpha.logical_shape[:-1])
            heads = alpha.logical_shape[-1]
            beta_role = "beta_output" if "beta_output" in writes else ("output" if "output" in writes else "")
            beta_bytes = _element_bytes(tensor(beta_role, output=True)) if beta_role else _element_bytes(alpha)
            return GdnGatingGeometry(batch, heads, _element_bytes(alpha), beta_bytes, aiv_count=launch.aiv_count)
        case TritonExtendedKernel.FUSED_GDN_PREPARE:
            mixed_qkv = tensor("mixed_qkv", output=True)
            tokens = mixed_qkv.logical_shape[0]
            qkv_width = prod(mixed_qkv.logical_shape[1:])
            core_role = "core_attn_out" if "core_attn_out" in writes else "z"
            core = tensor(core_role, output=True)
            core_width = prod(core.logical_shape[1:])
            b_role = "b" if "b" in writes else "beta"
            b_out = tensor(b_role, output=True)
            num_v_heads = prod(b_out.logical_shape[1:])
            if core.logical_shape[0] != tokens or b_out.logical_shape[0] != tokens:
                raise ModelingError("triton_invalid_fused_gdn_prepare_ports")
            return FusedGdnPrepareGeometry(
                tokens, qkv_width, core_width, num_v_heads,
                element_bytes=_element_bytes(mixed_qkv), ba_element_bytes=_element_bytes(b_out),
            )
        case TritonExtendedKernel.L2NORM:
            x = tensor("x")
            rows = prod(x.logical_shape[:-1])
            width = x.logical_shape[-1]
            out_role = "y" if "y" in writes else ("output" if "output" in writes else "")
            out_bytes = _element_bytes(tensor(out_role, output=True)) if out_role else _element_bytes(x)
            return L2NormGeometry(rows, width, _element_bytes(x), out_bytes, aiv_count=launch.aiv_count)
        case TritonExtendedKernel.LAYER_NORM_GATED:
            x = tensor("x")
            rows = prod(x.logical_shape[:-1])
            width = x.logical_shape[-1]
            w_role = "weight" if "weight" in reads else "w"
            weight = tensor(w_role)
            out_role = "y" if "y" in writes else ("out" if "out" in writes else "output")
            out = tensor(out_role, output=True)
            return GatedLayerNormGeometry(
                rows, width, group_size=launch.group_size,
                element_bytes=_element_bytes(x), output_bytes=_element_bytes(out),
                weight_bytes=_element_bytes(weight), has_z="z" in reads,
                has_bias="bias" in reads or "b" in reads, is_rms_norm="mean" not in writes,
            )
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
            if len(scores.logical_shape) != _ROTARY_3D_RANK or scores.logical_shape != candidate.logical_shape:
                raise ModelingError("triton_invalid_selector_shape")
            requests, depth, branches = scores.logical_shape
            return TreeWalkGeometry(requests, depth, branches, _element_bytes(scores),
                                    attrs.sample_probabilistic.value_or(isinstance(semantics, SpeculationSamplingSemantics) and semantics.consumes_rng))
        case TritonKernel.PACK_T1_PEER | TritonKernel.PACK_TOKEN_PEER | TritonKernel.PACK_TOKEN_PEER_TILED if "output_words" not in reads:
            payload, *stats = op.inputs
            if (payload.dtype != DTypeCode.BF16 or len(stats) not in (1, 2)
                    or any(p.dtype != DTypeCode.FP32 or payload.logical_shape[:-1] != p.logical_shape for p in stats)
                    or len(op.outputs) != 1 or op.outputs[0].dtype != DTypeCode.INT32):
                raise ModelingError("triton_invalid_dcp_pack_ports")
            rows = prod(stats[0].logical_shape)
            row_bytes = payload.logical_shape[-1] * _element_bytes(payload)
            peers, packet_words = op.outputs[0].logical_shape
            if rows * (row_bytes + _FP32_BYTES) != peers * packet_words * _WORD_BYTES:
                raise ModelingError("triton_invalid_dcp_packet_extent")
            return OutputGeometry(rows, row_bytes, rows // peers, from_stats=len(stats) == 2)
        case TritonKernel.WRITE_OUTPUT | TritonKernel.PACK_T1_PEER | TritonKernel.PACK_TOKEN_PEER | TritonKernel.PACK_TOKEN_PEER_TILED:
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
        case TritonKernel.FUSED_MERGE if isinstance(op.spec, VectorNormKernelSpec) and op.spec.dcp_lse_merge.present:
            # A packed AllToAll has one allocation, viewed as BF16 values
            # with an FP32 LSE tail. Charge each view once at its true width.
            merge = op.spec.dcp_lse_merge.value
            recv, = op.inputs
            out, = op.outputs
            rows, width = prod(out.logical_shape[:-1]), out.logical_shape[-1]
            if (not merge.fast or recv.dtype != DTypeCode.INT32 or out.dtype != DTypeCode.FP32
                    or recv.logical_shape != (merge.partitions, rows * (width // 2 + 1))):
                raise ModelingError("triton_invalid_merge_packet")
            return MergeGeometry(rows, width, merge.partitions, _WORD_BYTES // 2, _FP32_BYTES)
        case TritonKernel.FUSED_MERGE:
            out = tensor("out", output=True)
            partial, lse = tensor("partial_out"), tensor("partial_lse")
            width = out.logical_shape[-1]
            rows = prod(out.logical_shape[:-1])
            splits, rem = divmod(prod(partial.logical_shape), rows * width)
            if (rem or not splits or partial.logical_shape[-1] != width
                    or prod(lse.logical_shape) != rows * splits or lse.dtype != DTypeCode.FP32):
                raise ModelingError("triton_invalid_merge_ports")
            return MergeGeometry(rows, width, splits, _element_bytes(partial), max(_element_bytes(out), _FP32_BYTES))
        case TritonKernel.PENALTIES:
            logits = tensor("logits")
            return PenaltyGeometry(prod(logits.logical_shape[:-1]), logits.logical_shape[-1], _element_bytes(logits))
        case _:
            raise ModelingError(f"triton_profile_unsupported:{kernel}")


_DEFAULT_LAUNCH_GEOMETRY = TritonLaunchGeometry()


def triton_program_for_op(
    op: PhysicalKernelOp,
    launch: TritonLaunchGeometry = _DEFAULT_LAUNCH_GEOMETRY,
    *,
    stack: SealedStackState | None = None,
) -> TritonProgramSpec:
    """Bind a Triton profile to physical operands and the launch declaration."""
    abi = op.validate_executable_abi()
    labels = (abi.implementation_id, abi.aclnn_symbol, abi.abi_id, *abi.device_kernel_expansion, *abi.active_feature_flags)
    if deferred := next((label for label in labels if _SUPER_KERNEL.search(label)), ""):
        raise ModelingError(f"super_kernel_deferred_v0_2_1: unsupported Triton capability {deferred}")
    kernel_name = (
        abi.aclnn_symbol
        if abi.implementation_id == _INPLACE_COPY_IMPL and abi.aclnn_symbol == TritonExtendedKernel.FUSED_GDN_PREPARE
        else abi.implementation_id
    )
    kernel = _resolve_profile_kernel(kernel_name)
    if abi.launch_path != LaunchPath.TRITON.value:
        raise ModelingError(f"triton_invalid_profile_binding:{op.occurrence_key}:{kernel}")
    geometry = _physical_geometry(kernel, op, launch, stack=stack)
    program = profile_triton_kernel(kernel, geometry).program
    return replace(program, buffers=launch.buffers.value) if launch.buffers.present else program
