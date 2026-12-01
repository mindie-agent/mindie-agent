# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Shared tensor contract and finite lowering for MLA prolog.

[Role] Derive logical and issued matrix work, workspace transfers, and the
  occurrence-bound pipeline description from one per-owner phase graph.
[Invariants] Work is counted once from the same phase records used at runtime.
  Logical tensor dimensions are preserved through fractal and DMA padding.
[Timeouts & Locks] Two chunk shapes per owner group suffice, with no I/O or locks.
[Side-Effect Policy] Constructs value records and programs for the common engine.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import accumulate
from operator import index
from typing import Literal

from mindie_agent.contracts.vocabulary import build_unmodeled_onboarding_hint
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ParallelBranchSpec,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec

from ...mechanism import OperatorPlan, Work
from ...runtime.memory_physics import AddressRunPlan
from ..attention.common import planning_sequence_spans, sequence_layout_metadata
from ..contracts import OperatorPlanningContext
from ._lowering import (
    BF16_BYTES,
    FP32_BYTES,
    FRACTAL_K_BF16,
    FRACTAL_K_BYTE,
    FRACTAL_MN,
    MX_GROUP_SIZE,
    _activation,
    _align,
    _Chunk,
    _Demand,
    _dual_rows,
    _generic_projection,
    _GenericTiling,
    _parts,
    _Phase,
    _plane,
    _PrologProgramBuilder,
    _repeat_demand,
    _ResidentTiling,
    _summarize,
    _token_chunks,
    _transfer,
    _transfer_operands,
    _weight,
    ceil_div,
    fractal_issues,
)

TARGET_BACKEND: Literal["ascend"] = "ascend"
SOURCE_REF = SourceRef(
    repository="cann/ops-transformer",
    revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
    relative_path="attention/mla_prolog/op_host/mla_prolog_tiling_check.cpp",
    source_sha256="5e34239dabdf9a159d41b542401fc2bcf7c3551b6e6695c5d761dff5638e6d57",
)
FAMILY = "mla_prolog"
MLA_PROLOG_V4_RECIPE = "mla_prolog_v4_arch35"
ABI_V3 = "aclnnMlaPrologV3"
ABI_V3_NZ = "aclnnMlaPrologV3WeightNz"
ABI_V4_NZ = "aclnnMlaPrologV4WeightNz"
ABI_DSL = "tilelang_dsl.attn_prologue"
ACLNN_V3_ABIS = frozenset({ABI_V3, ABI_V3_NZ})
SUPPORTED_ABIS = ACLNN_V3_ABIS | {ABI_V4_NZ, ABI_DSL}
WEIGHT_QUANT_BF16 = 0
WEIGHT_QUANT_INT8 = 2
WEIGHT_QUANT_MXFP8 = 3
WEIGHT_QUANT_FP8 = 4
SUPPORTED_WEIGHT_MODES = frozenset({WEIGHT_QUANT_BF16, WEIGHT_QUANT_INT8, WEIGHT_QUANT_MXFP8})
KV_QUANT_NONE = 0
KV_QUANT_PER_TENSOR = 1
KV_QUANT_PER_TILE = 3
SUPPORTED_KV_MODES = frozenset({KV_QUANT_NONE, KV_QUANT_PER_TENSOR, KV_QUANT_PER_TILE})
PRECISIONS = {
    WEIGHT_QUANT_BF16: "bf16", WEIGHT_QUANT_INT8: "int8",
    WEIGHT_QUANT_MXFP8: "mxfp8", WEIGHT_QUANT_FP8: "fp8_e4m3",
}
INT32_BYTES = 4
# Cq and Ckv/Kr follow X_T, and Qc/Qr follows W_T. The governed full-quant
# contracts use matching X_T and W_T. Arch22 admits BF16 and INT8 only.
MATMUL_OUTPUT_BYTES = {"bf16": BF16_BYTES, "int8": INT32_BYTES, "fp8_e4m3": FP32_BYTES, "mxfp8": FP32_BYTES}
DEFAULT_PROLOG_HIDDEN = 7168
DEFAULT_PROLOG_HEADS = 16
DEFAULT_Q_LORA_RANK = 1536
DEFAULT_KV_LORA_RANK = 512
DEFAULT_QK_NOPE_DIM = 128
DEFAULT_QK_ROPE_DIM = 64
PAGED_CACHE_MODES = frozenset({"PA_BSND", "PA_NZ", "PA_BLK_BSND", "PA_BLK_NZ"})
BLOCK_PAGED_CACHE_MODES = frozenset({"PA_BLK_BSND", "PA_BLK_NZ"})
CACHE_MODES = PAGED_CACHE_MODES | {"BNSD", "BSND", "TND"}
SPLIT_M_MIN_TOKENS = 8192
SPLIT_M_HIDDEN_SIZES = frozenset({7168, 7680})
SPLIT_M_HEADS = 128
SLOT_INDEX_BYTES = 8
C8_BLOCK_SIZE = 128
RMSNORM_OPS_PER_ELEM = 5
MX_QUANT_OPS_PER_ELEM = 4
C8_QUANT_OPS_PER_ELEM = 4
ROPE_OPS_PER_ELEM = 6
COMPENSATED_SUM_OPS_PER_ELEM = 4
MATRIX_N_MIN = 64
KV_FIXED_N_MIN_AIC = 9
GROUP_COMPUTE_MIN_HEADS = 8
CQ_SCALE_SLOT_BYTES = 32
DEFAULT_STEP_BATCH = 128
WAVE_STEP_BATCH = 64
HIGH_THROUGHPUT_NOPE_WIDTH = 128
ACLNN_SUPPORTED_HIDDEN_SIZES: frozenset[int] = frozenset({
    1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192,
})
ACLNN_SUPPORTED_Q_LORA_RANKS: frozenset[int] = frozenset({1536, 2048})
ACLNN_SUPPORTED_NOPE_DIMS: frozenset[int] = frozenset({128, 192})
ACLNN_NO_ROPE_NOPE_DIM = 256
ACLNN_MAX_HEADS = 128


@dataclass(frozen=True, slots=True)
class PrologContract:
    tokens: int
    hidden_size: int
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    abi: str
    weight_quant_mode: int
    kv_cache_quant_mode: int
    query_quant_mode: int = 0
    cache_mode: str = "PA_BSND"
    do_rope: bool = True
    batch_seq_fused: bool = False
    actual_seq_len: tuple[int, ...] | None = None
    tile_size: int = C8_BLOCK_SIZE
    emit_query_norm_out: bool = True
    dsl_d_width: int = 0

    @property
    def is_dsl(self) -> bool:
        return self.abi == ABI_DSL

    @property
    def precision(self) -> str:
        return "fp8_e4m3" if self.is_dsl else PRECISIONS[self.weight_quant_mode]

    @property
    def per_token_quant(self) -> bool:
        return self.weight_quant_mode in {WEIGHT_QUANT_INT8, WEIGHT_QUANT_FP8}

    @property
    def logical_flops(self) -> int:
        return sum(_logical_matrix(self).values())

    @property
    def kv_row_bytes(self) -> int:
        if self.is_dsl:
            return self.dsl_d_width + BF16_BYTES * ceil_div(self.dsl_d_width, MX_GROUP_SIZE)
        latent, rope = self.kv_lora_rank, self.qk_rope_head_dim
        if self.kv_cache_quant_mode == KV_QUANT_NONE:
            return (latent + rope) * BF16_BYTES
        if self.kv_cache_quant_mode == KV_QUANT_PER_TENSOR:
            return latent + rope * BF16_BYTES
        return latent + rope * BF16_BYTES + ceil_div(latent, self.tile_size) * FP32_BYTES


def w_uk_ownership(num_heads: int, aic_cores: int) -> tuple[int, int]:
    if num_heads < 0 or aic_cores <= 0:
        raise ModelingError("mla_prolog_invalid_w_uk_geometry")
    if not num_heads:
        return 0, 0
    heads_per_owner = ceil_div(num_heads, aic_cores)
    return heads_per_owner, ceil_div(num_heads, heads_per_owner)


def uses_split_m(contract: PrologContract) -> bool:
    return (
        contract.weight_quant_mode == WEIGHT_QUANT_MXFP8
        and contract.tokens >= SPLIT_M_MIN_TOKENS
        and contract.hidden_size in SPLIT_M_HIDDEN_SIZES
        and contract.num_heads == SPLIT_M_HEADS
    )


def step_batch(contract: PrologContract) -> int:
    wave = (
        contract.weight_quant_mode in {WEIGHT_QUANT_BF16, WEIGHT_QUANT_FP8}
        or (contract.weight_quant_mode == WEIGHT_QUANT_INT8
            and contract.num_heads >= GROUP_COMPUTE_MIN_HEADS)
    )
    limit = (
        WAVE_STEP_BATCH if wave and contract.qk_nope_head_dim != HIGH_THROUGHPUT_NOPE_WIDTH
        else DEFAULT_STEP_BATCH
    )
    return min(contract.tokens, limit)


def _integer(value, name: str, minimum: int = 0) -> int:
    try:
        number = index(value)
    except TypeError:
        raise ModelingError(f"mla_prolog_invalid_{name}:{value!r}") from None
    if isinstance(value, bool) or number < minimum:
        raise ModelingError(f"mla_prolog_invalid_{name}:{value!r}")
    return number


def validate_contract(
    op: OpSpec, requested_abi: str | None = None, *, ctx: OperatorPlanningContext | None = None,
) -> PrologContract:
    metadata = dict(op.metadata)
    shape = op.local_shape or op.semantic_shape
    raw = {**metadata, **dict(metadata.get("prolog_v4_geometry") or {}),
           **dict(metadata.get("prolog_contract") or {})}
    weight = _integer(raw.get("weight_quant_mode", WEIGHT_QUANT_MXFP8), "weight_quant_mode")
    cache = _integer(raw.get("kv_cache_quant_mode", 1), "kv_cache_quant_mode")
    declared = raw.get("abi") or raw.get("native_kind")
    requested = requested_abi or raw.get("requested_abi")
    if requested and declared and requested != declared:
        raise ModelingError(f"mla_prolog_abi_conflict:{requested}:{declared}")
    abi = requested or declared or (ABI_V4_NZ if weight == WEIGHT_QUANT_MXFP8 else ABI_V3_NZ)
    if abi not in SUPPORTED_ABIS:
        raise ModelingError(f"mla_prolog_abi_unsupported:{abi}")
    raw_query = raw.get("query_quant_mode")
    if raw_query is None:
        query = 1 if (abi != ABI_DSL and cache == KV_QUANT_PER_TENSOR) else 0
    else:
        query = _integer(raw_query, "query_quant_mode")
    if weight not in SUPPORTED_WEIGHT_MODES or cache not in SUPPORTED_KV_MODES or query not in {0, 1}:
        raise ModelingError(f"mla_prolog_unsupported_quant_modes:{weight}:{cache}:{query}")
    tile_size = _integer(raw.get("tile_size", C8_BLOCK_SIZE), "tile_size", 1)
    if abi != ABI_DSL and tile_size != C8_BLOCK_SIZE:
        raise ModelingError(f"mla_prolog_invalid_tile_size:{tile_size}")

    dims = {
        "tokens": shape[0] if shape else 1,
        "hidden_size": DEFAULT_PROLOG_HIDDEN,
        "num_heads": shape[1] if len(shape) > 1 else DEFAULT_PROLOG_HEADS,
        "q_lora_rank": DEFAULT_Q_LORA_RANK,
        "kv_lora_rank": DEFAULT_KV_LORA_RANK,
        "qk_nope_head_dim": DEFAULT_QK_NOPE_DIM,
        "qk_rope_head_dim": DEFAULT_QK_ROPE_DIM,
    }
    for name, default in dims.items():
        dims[name] = _integer(raw.get(name, default), name,
                              0 if name in {"tokens", "qk_rope_head_dim"} else 1)
    rope = dims["qk_rope_head_dim"]
    do_rope = raw.get("do_rope")
    do_rope = bool(rope) if do_rope is None else bool(do_rope)
    if do_rope and (not rope or rope % 2):
        raise ModelingError(f"mla_prolog_invalid_rotary_width:{rope}")
    dsl_width = raw.get("dsl_d_width")
    if dsl_width is None:
        dsl_width = dims["kv_lora_rank"] + rope if abi == ABI_DSL else 0
    dsl_width = _integer(dsl_width, "dsl_d_width", int(abi == ABI_DSL))
    if abi == ABI_DSL and rope > dsl_width:
        raise ModelingError("mla_prolog_dsl_rope_exceeds_head_width")

    mode = raw.get("cache_mode", "PA_BSND")
    if mode not in CACHE_MODES:
        raise ModelingError(f"mla_prolog_unsupported_cache_mode:{mode}")
    batch_seq_fused = bool(raw.get("batch_seq_fused", False))
    actual = raw.get("actual_seq_len")
    if ctx is not None and ctx.requests:
        actual = tuple(span[0] for span in planning_sequence_spans(ctx, "TND" if batch_seq_fused else "BSH"))
        dims["tokens"] = sum(actual)
    if actual is not None:
        try:
            actual = tuple(_integer(v, "actual_seq_len") for v in actual)
        except TypeError:
            raise ModelingError("mla_prolog_invalid_actual_seq_len") from None
    if batch_seq_fused and mode in BLOCK_PAGED_CACHE_MODES and (actual is None or (dims["tokens"] and not actual)):
        raise ModelingError("mla_prolog_actual_seq_len_required")
    return PrologContract(
        **dims, abi=abi, weight_quant_mode=weight, kv_cache_quant_mode=cache,
        query_quant_mode=query, cache_mode=mode, do_rope=do_rope,
        batch_seq_fused=batch_seq_fused, actual_seq_len=actual,
        tile_size=tile_size,
        emit_query_norm_out=bool(raw.get("emit_query_norm_out", True)), dsl_d_width=dsl_width,
    )


def contract_for(op: OpSpec, ctx: OperatorPlanningContext) -> PrologContract:
    return validate_contract(op, ctx.requested_abi, ctx=ctx)


def _products(c: PrologContract) -> tuple[tuple[str, int, int, int, str], ...]:
    """Name, output width, reduction width, independent groups, precision."""
    rope, heads = c.qk_rope_head_dim, c.num_heads
    kv_width = c.dsl_d_width if c.is_dsl else c.kv_lora_rank + rope
    q_width = c.dsl_d_width if c.is_dsl else c.qk_nope_head_dim + rope
    mm1, mm2, mm3 = (("mm1_wqa", "mm2_wkv", "mm3_wqb") if c.is_dsl
                     else ("mm1_cq", "mm2_ckv_kr", "mm3_qc_qr"))
    products = (
        (mm1, c.q_lora_rank, c.hidden_size, 1, c.precision),
        (mm2, kv_width, c.hidden_size, 1, c.precision),
        (mm3, heads * q_width, c.q_lora_rank, 1, c.precision),
    )
    if c.is_dsl:
        return products
    return (*products, ("mm4_w_uk", c.kv_lora_rank, c.qk_nope_head_dim, heads, "bf16"))


def _logical_matrix(c: PrologContract) -> dict[str, int]:
    matrix: dict[str, int] = {}
    for _, n, k, groups, dtype in _products(c):
        matrix[dtype] = matrix.get(dtype, 0) + 2 * c.tokens * n * k * groups
    return {dtype: flops for dtype, flops in matrix.items() if flops}


def aclnn_contract_supported(c: PrologContract) -> tuple[bool, str]:
    """Validate CANN 9.3 ACLNN V3/V4 shape and quant-mode joint predicates."""
    if c.hidden_size not in ACLNN_SUPPORTED_HIDDEN_SIZES:
        return False, f"unsupported_hidden_size:{c.hidden_size}"
    if not (1 <= c.num_heads <= ACLNN_MAX_HEADS):
        return False, f"unsupported_num_heads:{c.num_heads}"
    if c.q_lora_rank not in ACLNN_SUPPORTED_Q_LORA_RANKS:
        return False, f"unsupported_q_lora_rank:{c.q_lora_rank}"
    if c.kv_lora_rank != DEFAULT_KV_LORA_RANK:
        return False, f"unsupported_kv_lora_rank:{c.kv_lora_rank}"
    if c.qk_rope_head_dim == DEFAULT_QK_ROPE_DIM:
        if c.qk_nope_head_dim not in ACLNN_SUPPORTED_NOPE_DIMS:
            return False, f"unsupported_qk_nope_head_dim:{c.qk_nope_head_dim}"
    elif c.qk_rope_head_dim == 0 and not c.do_rope:
        if c.qk_nope_head_dim != ACLNN_NO_ROPE_NOPE_DIM:
            return False, f"unsupported_qk_nope_head_dim:{c.qk_nope_head_dim}"
        if not (c.weight_quant_mode == WEIGHT_QUANT_INT8
                and c.kv_cache_quant_mode == KV_QUANT_PER_TILE
                and c.query_quant_mode == 0):
            return False, (
                f"unsupported_no_rope_quant_modes:{c.weight_quant_mode}:"
                f"{c.kv_cache_quant_mode}:{c.query_quant_mode}"
            )
    else:
        return False, f"unsupported_qk_rope_head_dim:{c.qk_rope_head_dim}"
    if c.weight_quant_mode == WEIGHT_QUANT_BF16 and c.kv_cache_quant_mode != KV_QUANT_NONE:
        return False, f"unsupported_bf16_kv_cache_quant_mode:{c.kv_cache_quant_mode}"
    expected_query = 1 if c.kv_cache_quant_mode == KV_QUANT_PER_TENSOR else 0
    if c.query_quant_mode != expected_query:
        return False, (
            f"unsupported_query_quant_mode:{c.weight_quant_mode}:"
            f"{c.kv_cache_quant_mode}:{c.query_quant_mode}"
        )
    return True, ""


def _minimum_prolog_io(c: PrologContract) -> tuple[float, float, float, float]:
    """Conservative physical (hbm, mte2, mte3, vector_ops) lower bound for L* soundness."""
    if c.tokens == 0:
        return 0.0, 0.0, 0.0, 0.0
    w_elem = BF16_BYTES if c.weight_quant_mode == WEIGHT_QUANT_BF16 else 1
    in_bytes = float(c.tokens * _activation(c.hidden_size, c.precision))
    weight_bytes = 0.0
    for name, n, k, groups, _ in _products(c):
        elem = BF16_BYTES if name == "mm4_w_uk" else w_elem
        weight_bytes += float(n * k * groups * elem)
    out_kv = float(c.tokens * c.kv_row_bytes)
    out_cq_norm = float(c.tokens * _activation(c.q_lora_rank, c.precision)) if c.emit_query_norm_out else 0.0
    read_b = in_bytes + weight_bytes
    if c.is_dsl:
        out_q = float(c.tokens * c.num_heads * c.dsl_d_width * BF16_BYTES)
        mte3_b = out_q + out_kv + out_cq_norm
        write_hbm_b = mte3_b
    else:
        out_q_nope = float(c.tokens * c.num_heads * c.kv_lora_rank * BF16_BYTES)
        out_q_rope = float(c.tokens * c.num_heads * c.qk_rope_head_dim * BF16_BYTES)
        out_q_quant = (
            float(c.tokens * c.num_heads * (c.kv_lora_rank + FP32_BYTES))
            if c.query_quant_mode else 0.0
        )
        # ACLNN mm4_w_uk writes query_out via fixpipe (HBM only), not AIV mte3.
        mte3_b = out_kv + out_q_rope + out_q_quant + out_cq_norm
        write_hbm_b = out_q_nope + mte3_b
    kv_norm_width = c.dsl_d_width if c.is_dsl else c.kv_lora_rank
    vec_ops = float(c.tokens * (
        RMSNORM_OPS_PER_ELEM * (c.q_lora_rank + kv_norm_width)
        + (ROPE_OPS_PER_ELEM * (c.num_heads + 1) * c.qk_rope_head_dim if c.do_rope else 0)
    ))
    return read_b + write_hbm_b, read_b, mte3_b, vec_ops


def make_op(
    *, op_id: str, tokens: int, hidden_size: int, num_heads: int,
    deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0,
    requests: tuple[str, ...] = (), phase: str = "decode",
    q_lora_rank: int = DEFAULT_Q_LORA_RANK, kv_lora_rank: int = DEFAULT_KV_LORA_RANK,
    qk_nope_head_dim: int = DEFAULT_QK_NOPE_DIM, qk_rope_head_dim: int = DEFAULT_QK_ROPE_DIM,
    abi: str | None = None, weight_quant_mode: int = WEIGHT_QUANT_MXFP8,
    kv_cache_quant_mode: int = 1, query_quant_mode: int | None = None, cache_mode: str = "PA_BSND",
    do_rope: bool | None = None, batch_seq_fused: bool = False,
    actual_seq_len: tuple[int, ...] | None = None, tile_size: int = C8_BLOCK_SIZE,
    emit_query_norm_out: bool = True, dsl_d_width: int | None = None,
) -> OpSpec:
    raw = {
        "tokens": tokens, "hidden_size": hidden_size, "num_heads": num_heads, "q_lora_rank": q_lora_rank,
        "kv_lora_rank": kv_lora_rank, "qk_nope_head_dim": qk_nope_head_dim, "qk_rope_head_dim": qk_rope_head_dim,
        "abi": abi, "weight_quant_mode": weight_quant_mode, "kv_cache_quant_mode": kv_cache_quant_mode,
        "query_quant_mode": query_quant_mode, "cache_mode": cache_mode, "do_rope": do_rope,
        "batch_seq_fused": batch_seq_fused, "actual_seq_len": actual_seq_len, "tile_size": tile_size,
        "emit_query_norm_out": emit_query_norm_out, "dsl_d_width": dsl_d_width,
    }
    op = OpSpec(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
        family="native_fusion", recipe=MLA_PROLOG_V4_RECIPE, source_boundary="kernel",
        semantic_shape=(), local_shape=(), padded_shape=(), launch_shape=(), dtype="bf16",
        metadata=(("prolog_contract", raw),),
    )
    c = validate_contract(op)
    width = c.dsl_d_width if c.is_dsl else c.kv_lora_rank + c.qk_rope_head_dim
    shape = (c.tokens, c.num_heads, width)
    matrix = _logical_matrix(c)
    hbm_bytes, mte2_bytes, mte3_bytes, vector_ops = _minimum_prolog_io(c)
    return replace(
        op, semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        flops=c.logical_flops, matrix_flops=tuple(matrix.items()),
        vector_ops=vector_ops, hbm_bytes=hbm_bytes, mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes,
        metadata=(("native_kind", c.abi), ("prolog_v4_geometry", asdict(c))),
    )


def unsupported(op: OpSpec, ctx: OperatorPlanningContext, reason: str) -> UnmodeledCapabilityError:
    arch = str(ctx.compute_arch.arch_id)
    return UnmodeledCapabilityError(
        capability=FAMILY, entry="mla_prolog.build", code=f"mla_prolog_{reason}:{arch}",
        message=f"{op.op_id} has no MLA prolog strategy for {reason} on {arch}",
        hints=(build_unmodeled_onboarding_hint(
            observed_op_type=FAMILY, observed_abi_summary={"arch_id": arch, "abi": ctx.requested_abi},
        ),),
    )


def _dequant_opt_enabled(c: PrologContract) -> bool:
    """CANN enableDequantOpt_ predicate (mla_prolog_tiling.cpp:585-592)."""
    return (
        c.weight_quant_mode in {WEIGHT_QUANT_MXFP8, WEIGHT_QUANT_FP8}
        or (c.weight_quant_mode == WEIGHT_QUANT_INT8 and c.num_heads >= GROUP_COMPUTE_MIN_HEADS)
    )


def _aclnn_workspace_bytes(c: PrologContract, step_rows: int, *, split_m: bool) -> int:
    """CANN CalcWorkSpace per-group slab size (mla_prolog_tiling.cpp:671-739)."""
    rank, latent, heads = c.q_lora_rank, c.kv_lora_rank, c.num_heads
    nope, rope = c.qk_nope_head_dim, c.qk_rope_head_dim
    if c.weight_quant_mode != WEIGHT_QUANT_BF16:
        per_row = (
            rank * (INT32_BYTES + BF16_BYTES)
            + (latent + rope) * INT32_BYTES
            + (heads * latent * BF16_BYTES if c.kv_cache_quant_mode == KV_QUANT_PER_TENSOR else 0)
        )
    else:
        per_row = 2 * rank * BF16_BYTES + (latent + rope) * BF16_BYTES
    per_row += heads * (nope + rope) * INT32_BYTES + heads * nope * BF16_BYTES
    if (split_m and c.weight_quant_mode == WEIGHT_QUANT_MXFP8
            and c.kv_cache_quant_mode in {KV_QUANT_NONE, KV_QUANT_PER_TENSOR}):
        per_row += heads * nope * BF16_BYTES
    scale_bytes = 0
    if _dequant_opt_enabled(c):
        slot = (_align(rank // MX_GROUP_SIZE, CQ_SCALE_SLOT_BYTES)
                if c.weight_quant_mode == WEIGHT_QUANT_MXFP8 else CQ_SCALE_SLOT_BYTES)
        scale_bytes = step_rows * slot
    return step_rows * per_row + scale_bytes


@dataclass
class _ChunkGraph:
    contract: PrologContract
    rows: int
    aics: tuple[int, ...]
    aivs: tuple[int, ...]
    l2: bool
    fixpipe_alignment: int | None
    phases: list[_Phase]
    cq_scale_slot_rows: int = 0
    token_runs: tuple[tuple[int, int], ...] = ()
    split_m: bool = False
    step_rows: int = 0

    def add(self, name: str, after: tuple[str, ...], demands) -> str:
        self.phases.append(_Phase(name, after, tuple(demands)))
        return name

    def _slices(self, product) -> list[tuple[int, int, int]]:
        name, n, _, groups, dtype = product
        k0 = FRACTAL_K_BF16 if dtype == "bf16" else FRACTAL_K_BYTE
        c = self.contract
        if groups > 1 or name == "mm4_w_uk":
            per, _ = w_uk_ownership(groups, len(self.aics))
            return [(n, start, min(per, groups - start)) for start in range(0, groups, per)]
        granule = k0
        if name == "mm3_qc_qr" and _dequant_opt_enabled(c):
            granule = c.qk_nope_head_dim + c.qk_rope_head_dim
        width = _align(ceil_div(n, len(self.aics)), granule)
        if name == "mm1_cq":
            width = max(width, MATRIX_N_MIN)
        if name == "mm2_ckv_kr" and len(self.aics) >= KV_FIXED_N_MIN_AIC:
            width = max(width, MATRIX_N_MIN)
        if len(self.aics) == 1:
            width = n
        return [(min(width, n - start), start, 1) for start in range(0, n, width)]

    def matrix(self, product, after=()):
        name, n, k, groups, dtype = product
        acc_bytes = MATMUL_OUTPUT_BYTES[dtype]
        k0 = FRACTAL_K_BF16 if dtype == "bf16" else FRACTAL_K_BYTE
        c, rows = self.contract, self.rows
        slices = self._slices(product)

        reads, operands, cubes, publish = [], [], [], []
        for owner, (cols, start, batches) in zip(self.aics, slices, strict=False):
            # CANN INT8 full-quant AIC loads pure INT8 operands; AIV consumes FP32 scales.
            per_token = name != "mm4_w_uk" and c.per_token_quant
            width = k if per_token else _activation(k, dtype)
            activation = (_plane(rows, width),)
            if self.token_runs and name in {"mm1_cq", "mm2_ckv_kr"}:
                activation = tuple(_plane(count, width, offset=offset * width) for offset, count in self.token_runs)
            weight = _weight(cols, k, dtype, k0)
            if name == "mm4_w_uk":
                head_width = k if c.weight_quant_mode != WEIGHT_QUANT_BF16 else k + c.qk_rope_head_dim
                stride = head_width * BF16_BYTES
                activation = tuple(_plane(rows, k * BF16_BYTES, stride=stride * c.num_heads,
                                          offset=head * stride)
                                   for head in range(start, start + batches))
                head_payload_stride = weight[0].rows * weight[0].row_bytes
                weight_payload = tuple(
                    _plane(weight[0].rows, weight[0].row_bytes, offset=head * head_payload_stride)
                    for head in range(start, start + batches)
                )
                weight_scales: tuple = ()
            else:
                weight_payload = (weight[0],)
                weight_scales = () if per_token else weight[1:]
            logical_weight = cols * k * (BF16_BYTES if dtype == "bf16" else 1)
            logical_weight += sum(run.rows * run.row_bytes for run in weight_scales)
            logical_input = sum(run.rows * run.row_bytes for run in activation)
            access = _transfer_operands(
                owner, "aic", "mte2_aic", name, (
                    ("act", activation),
                    ("weight", weight_payload),
                    ("weight_scale", weight_scales),
                ), l2=self.l2, logical_bytes=logical_input + batches * logical_weight,
            )
            pipe_bytes = access.work.resources["mte2_aic"]
            reads.append(access)
            operands.append(_Demand(owner, "aic", Work(resources={"mte1": pipe_bytes})))
            issues, issued = fractal_issues(rows, cols, k, k0)
            cubes.append(_Demand(owner, "aic", Work(matrix={dtype: issued * batches}), (
                ("logical_flops", 2 * rows * cols * k * batches), ("fractal_issues", issues * batches),
                ("issued_flops", issued * batches), ("heads", batches),
            )))
            if c.is_dsl:
                # The physical accumulator split has two equal row halves, including tail padding.
                half = _align(rows, FRACTAL_MN) // 2
                for peer, logical_rows in zip(self.aivs, _dual_rows(rows), strict=True):
                    sink = _transfer(owner, "aic", "fixpipe", name,
                                     _plane(half, _align(cols, FRACTAL_MN) * acc_bytes),
                                     write=True, gm=False, alignment=self.fixpipe_alignment,
                                     logical_bytes=logical_rows * cols * acc_bytes)
                    publish.append(replace(sink, audit=(*sink.audit, ("aiv_destination", peer))))
            else:
                offset, stride = (start * n, n * groups) if name == "mm4_w_uk" else (start, n)
                output = _plane(rows, cols * batches * acc_bytes, stride=stride * acc_bytes,
                                offset=offset * acc_bytes)
                publish.append(_transfer(owner, "aic", "fixpipe", name, output, write=True,
                                         l2=self.l2, alignment=self.fixpipe_alignment))

        load = self.add(name + "_mte2_aic", after, reads)
        operand = self.add(name + "_mte1", (load,), operands)
        cube = self.add(name + "_cube", (operand,), cubes)
        dst = "ub" if c.is_dsl else "gm"
        return self.add(name + "_fixpipe_" + dst, (cube,), publish)

    def vector(
        self, name: str, after: tuple[str, ...], *, read_rows: int = 0, params: int = 0,
        ops: int, write_rows: int = 0, publish_scale: bool = False,
        owners_work: tuple[tuple[int, int], ...] = (),
    ) -> str:
        work = owners_work
        if not work:
            owners = self.aivs if self.contract.is_dsl else self.aivs[:self.rows]
            rows_by_owner = _dual_rows(self.rows) if self.contract.is_dsl else _parts(self.rows, len(owners))
            work = tuple((owner, rows) for owner, rows in zip(owners, rows_by_owner) if rows)
        current = after
        if read_rows or params:
            load = self.add(name + "_mte2_aiv", current, (
                _transfer(owner, "aiv", "mte2_aiv", tensor, run, l2=self.l2)
                for owner, rows in work
                for tensor, run in ((name, _plane(rows, read_rows)), (name + "_params", _plane(1, params)))
                if run.row_bytes
            ))
            current = (load,)
        compute = self.add(name + "_vector", current, (
            _Demand(owner, "aiv", Work(resources={"vector": rows * ops})) for owner, rows in work
        ))
        if publish_scale:
            self.add("cq_scale_mte3_gm", (compute,), (
                _transfer(owner, "aiv", "mte3", "cq_scale", _plane(rows, CQ_SCALE_SLOT_BYTES),
                          write=True, l2=self.l2)
                for owner, rows in work
            ))
        if not write_rows:
            return compute
        return self.add(name + "_mte3_gm", (compute,), (
            _transfer(owner, "aiv", "mte3", name, _plane(rows, write_rows),
                      write=True, l2=self.l2)
            for owner, rows in work
        ))

    def resident_a(self, t: _ResidentTiling) -> tuple[str, str]:
        c = self.contract
        tile, rank, head = t.token_tile, c.q_lora_rank, c.dsl_d_width
        k = c.hidden_size // t.k_splits
        qa_cols = rank // t.column_tile
        total_cols = qa_cols + head // t.column_tile
        dtype = c.precision
        width = t.column_tile
        qa_publish, kv_publish, operands, cubes, loads = [], [], [], [], []
        twin = t.token_tiles == 2
        for job in range((1 if twin else t.token_tiles) * t.k_splits * t.a_groups):
            token_tile, split_group = divmod(job, t.k_splits * t.a_groups)
            split, group = divmod(split_group, t.a_groups)
            owner = self.aics[job % len(self.aics)]
            tiles = range(t.token_tiles) if twin else (token_tile,)
            live = sum(max(0, min(tile, c.tokens - idx * tile)) for idx in tiles)
            # Each job keeps its activation rows in L1 across QA and KV column tiles.
            a_bytes = _activation(k, dtype)
            scale_width = c.hidden_size // MX_GROUP_SIZE
            split_scales = k // MX_GROUP_SIZE
            first_row = tiles[0] * tile
            inputs = (
                _plane(tile * len(tiles), k, stride=c.hidden_size,
                       offset=first_row * c.hidden_size + split * k),
                _plane(tile * len(tiles), split_scales, stride=scale_width,
                       offset=first_row * scale_width + split * split_scales),
            )
            for column in range(group, total_cols, t.a_groups):
                is_qa = column < qa_cols
                name, output_width = ("qa_partials", rank) if is_qa else ("kv_partials", head)
                start = (column if is_qa else column - qa_cols) * width
                weight = _weight(width, k, dtype, FRACTAL_K_BYTE)
                allocs = (
                    (("act", (inputs[0],)), ("act_scale", (inputs[1],))) if inputs else ()
                ) + (("weight", (weight[0],)), ("weight_scale", weight[1:]))
                loads.append(_transfer_operands(owner, "aic", "mte2_aic", name, allocs, l2=self.l2))
                inputs = ()
                operand_bytes = AddressRunPlan(weight).aligned_copy_bytes() + tile * a_bytes * len(tiles)
                operands.append(_Demand(owner, "aic", Work(resources={"mte1": operand_bytes})))
                issues, flops = fractal_issues(tile, width, k, FRACTAL_K_BYTE)
                cubes.append(_Demand(owner, "aic", Work(matrix={dtype: flops * len(tiles)}), (
                    ("split", split), ("logical_flops", 2 * live * width * k),
                    ("fractal_issues", issues * len(tiles)),
                )))
                stride = output_width * FP32_BYTES
                offset = ((split * t.token_tiles + tiles[0]) * tile * output_width + start) * FP32_BYTES
                writes = qa_publish if is_qa else kv_publish
                demand = _transfer(owner, "aic", "fixpipe", name,
                                   _plane(tile * len(tiles), width * FP32_BYTES, stride=stride, offset=offset),
                                   write=True, l2=self.l2, alignment=t.gm_alignment,
                                   logical_bytes=live * width * FP32_BYTES)
                writes.append(replace(demand, audit=(*demand.audit, ("split", split))))
        load = self.add("a1_mte2_aic", (), loads)
        operand = self.add("a1_mte1", (load,), operands)
        cube = self.add("a1_cube", (operand,), cubes)
        return (self.add("mm1_wqa_fixpipe_gm", (cube,), qa_publish),
                self.add("mm2_wkv_fixpipe_gm", (cube,), kv_publish))

    def resident_reduce(self, name, width, after, t: _ResidentTiling) -> str:
        row = width * FP32_BYTES
        stride = t.token_tiles * t.token_tile * row
        return self.add(name + "_mte2_aiv", after, (
            _transfer(owner, "aiv", "mte2_aiv", name, *(
                _plane(t.k_splits, row, stride=stride, offset=idx * row)
                for idx in range(lane, self.rows, len(self.aivs))
            ), l2=self.l2)
            for lane, owner in enumerate(self.aivs[:self.rows])
        ))

    def resident_b(self, t: _ResidentTiling, pairs, after: str) -> tuple[tuple[int, int], ...]:
        c = self.contract
        tile, panel, rank = t.token_tile, t.panel, c.q_lora_rank
        half = tile // 2
        panels = c.num_heads * c.dsl_d_width // panel
        twin = t.token_tiles == 2
        loads, operands, cubes, publish, outputs, tables = [], [], [], [], [], []
        ub_slots = {}
        for job in range((1 if twin else t.token_tiles) * t.b_groups):
            token_tile, group = divmod(job, t.b_groups)
            owner, peers = pairs[job % len(pairs)]
            tiles = range(t.token_tiles) if twin else (token_tile,)
            activations = (_plane(tile * len(tiles), rank), _plane(tile * len(tiles), rank // MX_GROUP_SIZE))
            loads.append(_transfer_operands(
                owner, "aic", "mte2_aic", "qr",
                (("act", (activations[0],)), ("act_scale", (activations[1],))),
                l2=self.l2,
            ))
            tables.extend(_transfer(peer, "aiv", "mte2_aiv", "rope_tables",
                                    _plane(half * len(tiles), 2 * c.qk_rope_head_dim * FP32_BYTES), l2=self.l2)
                          for peer in peers)
            for column in range(group, panels, t.b_groups):
                weight = _weight(panel, rank, c.precision, FRACTAL_K_BYTE)
                # The resident panel prefetch loads the whole head's scale rows.
                scales = _plane(c.dsl_d_width, rank // MX_GROUP_SIZE)
                loads.append(_transfer_operands(
                    owner, "aic", "mte2_aic", "wqb",
                    (("weight", (weight[0],)), ("weight_scale", (scales,))),
                    l2=self.l2,
                ))
                operand_bytes = AddressRunPlan(weight).aligned_copy_bytes()
                operand_bytes += len(tiles) * tile * _activation(rank, c.precision)
                operands.append(_Demand(owner, "aic", Work(resources={"mte1": operand_bytes})))
                _, issued = fractal_issues(tile, panel, rank, FRACTAL_K_BYTE)
                cubes.append(_Demand(owner, "aic", Work(matrix={c.precision: issued * len(tiles)})))
                rope_ops = (c.qk_rope_head_dim * ROPE_OPS_PER_ELEM
                            if (column + 1) * panel % c.dsl_d_width == 0 else 0)
                for lane, peer in enumerate(peers):
                    live = sum(max(0, min(half, self.rows - idx * tile - lane * half)) for idx in tiles)
                    rows = half * len(tiles)
                    local = _transfer(owner, "aic", "fixpipe", "wqb",
                                      _plane(rows, panel * FP32_BYTES), write=True, gm=False,
                                      alignment=self.fixpipe_alignment, logical_bytes=live * panel * FP32_BYTES)
                    publish.append(replace(local, audit=(*local.audit, ("aiv_destination", peer))))
                    outputs.append((peer, rows, live, rope_ops))
                    ub_slots[peer] = 2 * half * panel * FP32_BYTES
        load = self.add("mm3_wqb_mte2_aic", (after,), loads)
        operand = self.add("mm3_wqb_mte1", (load,), operands)
        cube = self.add("mm3_wqb_cube", (operand,), cubes)
        local = self.add("mm3_wqb_fixpipe_ub", (cube,), publish)
        tables_ready = self.add("query_out_mte2_aiv", (after,), tables)
        compute = self.add("query_out_vector", (local, tables_ready), (
            _Demand(peer, "aiv", Work(resources={"vector": rows * (panel + rope)}))
            for peer, rows, _, rope in outputs
        ))
        self.add("query_out_mte3_gm", (compute,), (
            _transfer(peer, "aiv", "mte3", "query_out", _plane(rows, panel * BF16_BYTES),
                      write=True, l2=self.l2, logical_bytes=live * panel * BF16_BYTES)
            for peer, rows, live, _ in outputs
        ))
        return tuple(ub_slots.items())

    def lower_resident(self, t: _ResidentTiling, pairs) -> _Chunk:
        c = self.contract
        rank, head = c.q_lora_rank, c.dsl_d_width
        owners = tuple((owner, rows) for owner, rows in zip(self.aivs, _parts(self.rows, len(self.aivs))) if rows)
        qa, kv = self.resident_a(t)
        qa_read = self.resident_reduce("qa_partials", rank, (qa,), t)
        qr = self.vector("cq_norm", (qa_read,), params=rank * FP32_BYTES, owners_work=owners,
                         ops=rank * (t.k_splits - 1 + RMSNORM_OPS_PER_ELEM + MX_QUANT_OPS_PER_ELEM),
                         write_rows=_activation(rank, c.precision))
        if c.emit_query_norm_out:
            self.add("query_norm_out_mte3_gm", (qr,), (
                _transfer(owner, "aiv", "mte3", "query_norm_out", _plane(rows, rank * BF16_BYTES),
                          write=True, l2=self.l2) for owner, rows in owners
            ))
        kv_read = self.resident_reduce("kv_partials", head, (kv, qr), t)
        rope = c.qk_rope_head_dim
        self.vector("kv_cache", (kv_read,), params=head * FP32_BYTES, owners_work=owners,
                    read_rows=2 * rope * FP32_BYTES + (SLOT_INDEX_BYTES if c.cache_mode in PAGED_CACHE_MODES else 0),
                    ops=head * (t.k_splits - 1 + RMSNORM_OPS_PER_ELEM + C8_QUANT_OPS_PER_ELEM) + rope * ROPE_OPS_PER_ELEM,
                    write_rows=c.kv_row_bytes)
        ub = self.resident_b(t, pairs, qr)
        return _Chunk(1, tuple(self.phases), t.token_tiles * t.token_tile * t.k_splits * (rank + head) * FP32_BYTES, ub)

    def lower_generic(self, t: _GenericTiling, pairs, gm_alignment: int) -> _Chunk:
        c = self.contract
        mm1, mm2, mm3 = _products(c)
        rank, head = mm1[1], mm2[1]
        padded = _align(self.rows, t.token_tile)
        qa_jobs = padded // t.token_tile * (rank // t.column_tile) * t.k_splits
        writes = []
        for product, start in ((mm1, 0), (mm2, 0 if t.separate_projections else qa_jobs)):
            name, width, hidden, _, _ = product
            loads, operands, cubes, stores = _generic_projection(
                name, self.rows, width, hidden, self.aics, t, start, l2=self.l2, alignment=gm_alignment,
            )
            load = self.add(name + "_mte2_aic", tuple(writes) if t.separate_projections else (), loads)
            operand = self.add(name + "_mte1", (load,), operands)
            cube = self.add(name + "_cube", (operand,), cubes)
            writes.append(self.add(name + "_fixpipe_gm", (cube,), stores))

        full, tail = divmod(self.rows, t.reduce_tile)
        work = tuple((owner, tiles * t.reduce_tile + (tail if lane == full % len(self.aivs) else 0))
                     for lane, (owner, tiles) in enumerate(zip(self.aivs, _parts(full, len(self.aivs)))))
        work = tuple((owner, rows) for owner, rows in work if rows)
        qa_dep = (writes[0],) if t.separate_projections else tuple(writes)
        qa = self.generic_reduce("qa_partials", rank, qa_dep, t, work, COMPENSATED_SUM_OPS_PER_ELEM)
        qr = self.vector("cq_norm", (qa,), params=rank * FP32_BYTES, owners_work=work,
                         ops=rank * (RMSNORM_OPS_PER_ELEM + MX_QUANT_OPS_PER_ELEM), write_rows=_activation(rank, c.precision))
        if c.emit_query_norm_out:
            self.add("query_norm_out_mte3_gm", (qr,), (
                _transfer(owner, "aiv", "mte3", "query_norm_out", _plane(rows, rank * BF16_BYTES),
                          write=True, l2=self.l2) for owner, rows in work
            ))
        kv = self.generic_reduce("kv_partials", head, (writes[1], qr), t, work, 1)
        rope = c.qk_rope_head_dim if c.do_rope else 0
        self.vector("kv_cache", (kv,), params=head * FP32_BYTES, owners_work=work,
                    read_rows=2 * rope * FP32_BYTES + (SLOT_INDEX_BYTES if c.cache_mode in PAGED_CACHE_MODES else 0),
                    ops=head * (RMSNORM_OPS_PER_ELEM + C8_QUANT_OPS_PER_ELEM) + rope * ROPE_OPS_PER_ELEM,
                    write_rows=c.kv_row_bytes)
        self.generic_b(mm3, qr, pairs, t.qb_token_tile or t.token_tile)
        return _Chunk(1, tuple(self.phases), padded * t.k_splits * (rank + head) * FP32_BYTES)

    def generic_reduce(self, name, width, after, t: _GenericTiling, work, ops_per_addition) -> str:
        splits, row_bytes = t.k_splits, width * FP32_BYTES
        read = self.add(name + "_mte2_aiv", after, (
            _transfer(owner, "aiv", "mte2_aiv", name, _plane(_align(rows, t.reduce_tile) * splits, row_bytes),
                      l2=self.l2, logical_bytes=rows * splits * row_bytes)
            for owner, rows in work
        ))
        if splits == 1:
            return read
        return self.vector(name + "_reduce", (read,), owners_work=work,
                           ops=width * (splits - 1) * ops_per_addition)

    def generic_b(self, mm3, qr, pairs, token_tile: int | None = None) -> None:
        # Generic DSL QB loads padded QR rows and splits each head across paired AIVs by columns.
        c = self.contract
        rope = c.qk_rope_head_dim if c.do_rope else 0
        tile = max(FRACTAL_MN, token_tile or step_batch(c))
        full, tail = divmod(self.rows, tile)
        num_pairs, heads, head_width, rank, dtype = len(pairs), c.num_heads, c.dsl_d_width, mm3[2], mm3[4]
        name = mm3[0]
        weight = _weight(head_width, rank, dtype, FRACTAL_K_BYTE)
        logical_weight = head_width * rank + sum(run.rows * run.row_bytes for run in weight[1:])
        reads, operands, cubes, publish, rope_reads, vecs, stores = [], [], [], [], [], [], []
        job_offset = 0
        for size, tile_count in ((tile, full), (tail, int(bool(tail)))):
            if not tile_count:
                continue
            padded_rows = _align(size, FRACTAL_MN)
            act_run = _plane(padded_rows, rank)
            act_scale_run = _plane(padded_rows, rank // MX_GROUP_SIZE)
            logical_input = size * (rank + rank // MX_GROUP_SIZE)
            issues, issued = fractal_issues(padded_rows, head_width, rank, FRACTAL_K_BYTE)
            total_jobs = tile_count * heads
            for idx, (owner, peers) in enumerate(pairs):
                first = (idx - job_offset) % num_pairs
                if first >= total_jobs:
                    continue
                n_jobs = ceil_div(total_jobs - first, num_pairs)
                load = _transfer_operands(
                    owner, "aic", "mte2_aic", name, (
                        ("act", (act_run,)),
                        ("act_scale", (act_scale_run,)),
                        ("weight", (weight[0],)),
                        ("weight_scale", weight[1:]),
                    ), l2=self.l2, logical_bytes=logical_input + logical_weight,
                )
                pipe_bytes = load.work.resources["mte2_aic"]
                reads.append(_repeat_demand(load, n_jobs))
                operands.append(_Demand(owner, "aic", Work(resources={"mte1": pipe_bytes * n_jobs})))
                cubes.append(_Demand(owner, "aic", Work(matrix={dtype: issued * n_jobs}), (
                    ("logical_flops", 2 * size * head_width * rank * n_jobs),
                    ("fractal_issues", issues * n_jobs),
                    ("issued_flops", issued * n_jobs),
                    ("heads", n_jobs),
                )))
                col_start = 0
                for peer, cols in zip(peers, _parts(head_width, len(peers)), strict=True):
                    sink = _transfer(
                        owner, "aic", "fixpipe", name,
                        _plane(padded_rows, _align(cols, FRACTAL_MN) * FP32_BYTES),
                        write=True, gm=False, alignment=self.fixpipe_alignment,
                        logical_bytes=size * cols * FP32_BYTES,
                    )
                    publish.append(_repeat_demand(
                        replace(sink, audit=(*sink.audit, ("aiv_destination", peer))), n_jobs,
                    ))
                    col_end = col_start + cols
                    rope_cols = max(0, col_end - max(col_start, head_width - rope))
                    if rope:
                        rope_reads.append(_repeat_demand(
                            _transfer(peer, "aiv", "mte2_aiv", "query_out",
                                      _plane(size, 2 * rope * FP32_BYTES), l2=self.l2),
                            n_jobs,
                        ))
                    vecs.append(_Demand(peer, "aiv", Work(resources={
                        "vector": size * (cols + rope_cols * ROPE_OPS_PER_ELEM) * n_jobs,
                    })))
                    stores.append(_repeat_demand(
                        _transfer(peer, "aiv", "mte3", "query_out",
                                  _plane(size, cols * BF16_BYTES, stride=head_width * BF16_BYTES,
                                         offset=col_start * BF16_BYTES),
                                  write=True, l2=self.l2),
                        n_jobs,
                    ))
                    col_start = col_end
            job_offset = (job_offset + total_jobs) % num_pairs
        load_phase = self.add(name + "_mte2_aic", (qr,), reads)
        mte1_phase = self.add(name + "_mte1", (load_phase,), operands)
        cube_phase = self.add(name + "_cube", (mte1_phase,), cubes)
        fixpipe_phase = self.add(name + "_fixpipe_ub", (cube_phase,), publish)
        vec_after = (fixpipe_phase,)
        if rope_reads:
            vec_after = (self.add("query_out_mte2_aiv", (fixpipe_phase,), rope_reads),)
        vec_phase = self.add("query_out_vector", vec_after, vecs)
        self.add("query_out_mte3_gm", (vec_phase,), stores)

    def lower(self, count: int) -> _Chunk:
        c = self.contract
        rank, latent, heads = c.q_lora_rank, c.kv_lora_rank, c.num_heads
        nope, rope = c.qk_nope_head_dim, c.qk_rope_head_dim
        quantized = c.weight_quant_mode != WEIGHT_QUANT_BF16
        per_token = c.per_token_quant
        dequant_opt = _dequant_opt_enabled(c)
        if c.weight_quant_mode == WEIGHT_QUANT_MXFP8:
            mx_scales = ceil_div(rank, MX_GROUP_SIZE)
            # CANN always writes workspace deQuantScaleCqGm_ and adds optional
            # dequant_scale_q_norm_out when queryNormFlag == 1.
            norm_row = (
                rank + _align(mx_scales, CQ_SCALE_SLOT_BYTES)
                + (mx_scales if c.emit_query_norm_out else 0)
            )
        elif per_token:
            norm_row = rank + (FP32_BYTES if c.emit_query_norm_out else 0)
        else:
            norm_row = rank * BF16_BYTES
        rope_ops = rope * ROPE_OPS_PER_ELEM if c.do_rope else 0
        rope_tables = 2 * rope * BF16_BYTES if c.do_rope else 0
        mm1, mm2, mm3, *uk = _products(c)
        mm3_blocks = len(self._slices(mm3))
        cq_bytes, ckv_bytes, qcqr_bytes = (MATMUL_OUTPUT_BYTES[p[-1]] for p in (mm1, mm2, mm3))
        cq = self.matrix(mm1)
        ckv = self.matrix(mm2)
        self.vector(
            "kv_cache", (ckv,), read_rows=mm2[1] * ckv_bytes
            + (FP32_BYTES if per_token else 0)
            + (rope_tables if dequant_opt else 0)
            + (SLOT_INDEX_BYTES if c.cache_mode in PAGED_CACHE_MODES else 0),
            params=latent * BF16_BYTES + ((latent + rope) * FP32_BYTES if per_token else 0),
            ops=latent * RMSNORM_OPS_PER_ELEM + rope_ops
            + (C8_QUANT_OPS_PER_ELEM * latent if c.kv_cache_quant_mode else 0),
            write_rows=c.kv_row_bytes,
        )
        cq_norm = self.vector(
            "cq_norm", (cq,), read_rows=rank * cq_bytes + (FP32_BYTES if per_token else 0),
            params=rank * BF16_BYTES + (rank * FP32_BYTES if per_token else 0), ops=rank * (
                RMSNORM_OPS_PER_ELEM + (MX_QUANT_OPS_PER_ELEM if quantized else 0)
            ), write_rows=norm_row, publish_scale=bool(self.cq_scale_slot_rows),
        )
        cq_ready = (cq_norm,)
        if self.cq_scale_slot_rows:
            # All launched AIVs copy the host step slot, including on the tail.
            cq_ready = (self.add("cq_scale_mte2_aiv", (cq_norm, "cq_scale_mte3_gm"), (
                _transfer(owner, "aiv", "mte2_aiv", "cq_scale",
                          _plane(self.cq_scale_slot_rows, CQ_SCALE_SLOT_BYTES), l2=self.l2)
                for owner in self.aivs
            )),)
        query = self.matrix(mm3, cq_ready)
        qc = query
        if quantized:
            qc = self.vector("qc_dequant", (query,), read_rows=heads * nope * qcqr_bytes,
                             params=heads * nope * FP32_BYTES if per_token else 0,
                             ops=heads * nope, write_rows=heads * nope * BF16_BYTES)
        if rope:
            # Non-dequantOpt shares one CopyInSinCos load; dequantOpt replicates
            # CopyInSinCos across mm3_blocks owner pairs alongside kv_cache's load.
            q_rope_tables = rope_tables * (mm3_blocks if dequant_opt else 1)
            self.vector("query_rope", (query,), read_rows=heads * rope * qcqr_bytes + q_rope_tables,
                        params=heads * rope * FP32_BYTES if per_token else 0,
                        ops=heads * (rope_ops + (rope if per_token else 0)),
                        write_rows=heads * rope * BF16_BYTES)
        absorb = self.matrix(uk[0], (qc,))
        if c.query_quant_mode:
            self.vector("query_quant", (absorb,), read_rows=heads * latent * BF16_BYTES,
                        ops=heads * latent * C8_QUANT_OPS_PER_ELEM,
                        write_rows=heads * (latent + FP32_BYTES))
        workspace_bytes = _aclnn_workspace_bytes(
            c, self.step_rows or self.rows, split_m=self.split_m,
        )
        return _Chunk(count, tuple(self.phases), workspace_bytes)


def _unsupported_for_ctx(ctx: OperatorPlanningContext, reason: str) -> UnmodeledCapabilityError:
    arch = str(ctx.compute_arch.arch_id)
    op_id = ctx.occurrence.op_id
    return UnmodeledCapabilityError(
        capability=FAMILY, entry="mla_prolog.build", code=f"mla_prolog_{reason}:{arch}",
        message=f"{op_id} has no MLA prolog strategy for {reason} on {arch}",
        hints=(build_unmodeled_onboarding_hint(
            observed_op_type=FAMILY, observed_abi_summary={"arch_id": arch, "abi": ctx.requested_abi},
        ),),
    )


def build_plan(
    c: PrologContract, ctx: OperatorPlanningContext, *, sources: tuple[SourceRef, ...],
    mode: str, resident: _ResidentTiling | None = None, generic: _GenericTiling | None = None,
    fixpipe_alignment: int | None = None,
    pairs: tuple[tuple[int, tuple[int, ...]], ...] = (),
    cq_scale: bool = False,
) -> OperatorPlan:
    if not c.is_dsl:
        ok, reason = aclnn_contract_supported(c)
        if not ok:
            raise _unsupported_for_ctx(ctx, reason)
    aic, aiv = ctx.effective_aic_cores, ctx.effective_aiv_cores
    split_m = mode == "split_m"
    if min(aic, aiv) < 1 and c.tokens:
        raise ModelingError("mla_prolog_requires_aic_and_aiv_owners")
    dsl_tiling = resident or generic
    chunk_size = dsl_tiling.token_tile if dsl_tiling else step_batch(c)
    if fixpipe_alignment is None and not c.is_dsl and c.tokens and ctx.datapath.usable_paths:
        fixpipe_alignment = ctx.datapath.route("l0c", "gm").path.alignment_bytes
    l2 = "l2" in ctx.geometry.rates or "l2" in ctx.geometry.resource_units
    if l2 and ctx.requests and ctx.admission_memory_view is not None:
        l2 = ctx.admission_memory_view.effective_l2_bytes(ctx.geometry.rank or 0) > 0
    groups = []
    if c.tokens and not c.is_dsl:
        if split_m:
            groups = [(rows, (owner,), peers) for (owner, peers), rows in zip(
                pairs, _parts(c.tokens, len(pairs)), strict=True,
            ) if rows]
        else:
            groups = [(c.tokens, tuple(range(aic)), tuple(range(aiv)))]

    programs = []
    if dsl_tiling:
        aics = tuple(owner for owner, _ in pairs)
        aivs = tuple(peer for _, peers in pairs for peer in peers)
        graph = _ChunkGraph(c, c.tokens, aics, aivs, l2, fixpipe_alignment, [])
        if resident:
            programs.append((graph.lower_resident(resident, pairs),))
        elif generic:
            gm_alignment = ctx.datapath.route("l0c", "gm").path.alignment_bytes
            programs.append((graph.lower_generic(generic, pairs, gm_alignment),))
    spans = planning_sequence_spans(ctx, "TND" if c.batch_seq_fused else "BSH")
    token_start = 0
    for rows, aics, aivs in groups:
        group_step = min(rows, chunk_size)
        full, tail = divmod(rows, chunk_size)
        chunks = (_token_chunks(spans, token_start, rows, chunk_size) if spans else
                  ((chunk_size, full, ()), (tail, int(bool(tail)), ())))
        programs.append(tuple(
            _ChunkGraph(c, size, aics, aivs, l2, fixpipe_alignment, [],
                        cq_scale_slot_rows=group_step if cq_scale else 0, token_runs=addresses,
                        split_m=split_m, step_rows=group_step).lower(count)
            for size, count, addresses in chunks if count
        ))
        token_start += rows
    program = _PrologProgramBuilder(tuple(programs), ctx.datapath.aic_count, ctx.datapath.aiv_count,
                                    ctx.stream_owners if c.is_dsl else None)
    work, spec = _summarize(program, FAMILY, c.abi, sources)
    per, owners = (0, 0) if c.is_dsl or not c.tokens else (
        (c.num_heads, aic) if split_m else w_uk_ownership(c.num_heads, aic)
    )
    return OperatorPlan(work, program, {
        "execution_class": "mixed_aic_aiv", "governed_family": FAMILY,
        "arch_id": str(ctx.compute_arch.arch_id), "implementation": c.abi,
        "split_mode": mode, "step_batch": chunk_size, "l1_reuse": resident is not None,
        "k_splits": dsl_tiling.k_splits if dsl_tiling else 1,
        "heads_per_owner": per, "w_uk_owners": owners, "kv_row_bytes": c.kv_row_bytes,
        "weight_quant_mode": c.weight_quant_mode, "kv_cache_quant_mode": c.kv_cache_quant_mode,
        "do_rope": c.do_rope, "logical_flops": c.logical_flops, "source_program": sources[0].to_dict(),
        "issued_flops": sum(work.matrix.values()),
        "workspace_slot_bytes": sum(max(chunk.workspace_bytes for chunk in group) for group in programs),
        **sequence_layout_metadata(ctx, "TND" if c.batch_seq_fused else "BSH"),
    }, pipeline_spec=spec)


def _physical_prolog(op: PhysicalKernelOp, spec: AttentionKernelSpec, hw: ResolvedHardwareEnv) -> PrologContract:
    p = spec.prolog
    if p is None or spec.variant != "mla_prolog":
        raise ValueError("mla_prolog_requires_typed_prolog_parameters")
    abi = op.abi_binding
    if not abi.abi_available or abi.aclnn_symbol not in ACLNN_V3_ABIS | {ABI_V4_NZ}:
        raise ValueError(f"mla_prolog_requires_resolved_native_abi:{abi.aclnn_symbol}")
    weight, cache = p.weight_quant_mode, p.kv_cache_quant_mode
    if weight not in SUPPORTED_WEIGHT_MODES | {WEIGHT_QUANT_FP8} or cache not in SUPPORTED_KV_MODES:
        raise ValueError(f"mla_prolog_unsupported_quant_modes:{weight}:{cache}")
    if hw.soc_arch != "A5" and (weight in {WEIGHT_QUANT_MXFP8, WEIGHT_QUANT_FP8} or abi.aclnn_symbol == ABI_V4_NZ):
        raise ValueError(f"mla_prolog_abi_unsupported_on_arch:{abi.aclnn_symbol}:{hw.soc_arch}")
    if hw.soc_arch == "A5" and not p.qk_rope_head_dim:
        raise ValueError("mla_prolog_arch35_requires_rotary_width")
    if spec.query_tokens < 0 or p.do_rope and not p.qk_rope_head_dim:
        raise ValueError("mla_prolog_invalid_token_or_rotary_extent")
    if p.batch_seq_fused and p.cache_mode == "paged" and spec.query_tokens and not spec.sequences:
        raise ValueError("mla_prolog_actual_seq_len_required")
    if p.dsl_d_width:
        raise ValueError("mla_prolog_native_abi_conflicts_with_dsl_geometry")
    if weight == WEIGHT_QUANT_BF16 and spec.query_dtype not in {"bf16", "bfloat16"}:
        raise ValueError(f"mla_prolog_unsupported_unquantized_dtype:{spec.query_dtype}")
    mode = {"paged": spec.kv_layout if spec.kv_layout in PAGED_CACHE_MODES else "PA_BSND",
            "contiguous": "TND" if p.batch_seq_fused else "BSND", "packed_latent": "PA_BLK_NZ"}[p.cache_mode]
    if p.draft_cache_contiguous:
        mode = "TND"
    contract = PrologContract(
        spec.query_tokens, p.hidden_size, spec.num_q_heads, p.q_lora_rank, p.kv_lora_rank,
        p.qk_nope_head_dim, p.qk_rope_head_dim, abi.aclnn_symbol, weight, cache, p.query_quant_mode,
        mode, p.do_rope, p.batch_seq_fused, tuple(q for q, _ in spec.sequences),
        emit_query_norm_out=p.emit_query_norm_out,
    )
    supported, reason = aclnn_contract_supported(contract)
    if not supported:
        raise ValueError(f"mla_prolog_{reason}")
    return contract


def _leaf_stage(
    name: str, demand: _Demand, arch: DieMicroarchSpec, die: int, fixpipe_rate: float | None,
) -> tuple[LeafStageSpec, ResourceWorkTerms]:
    work = demand.work
    gm = demand.gm_transfer
    access = ()
    read = write = sectors = 0
    if gm is not None:
        bypass = not arch.l2_bytes
        plans = tuple(replace(
            plan, sector_bytes=arch.hbm_burst_granule_bytes if bypass else arch.l2_sector_bytes,
            hbm_burst_granule_bytes=arch.hbm_burst_granule_bytes,
        ) for plan in gm.allocations)
        counts = tuple(plan.dram_sector_and_service() for plan in plans)
        sectors = sum(count for count, _ in counts) * gm.repeats
        service = round(sum(amount for _, amount in counts) * gm.repeats)
        aligned = sum(plan.aligned_copy_bytes() for plan in plans) * gm.repeats
        access = (DirectionalHbmAccess(
            die, gm.direction, gm.logical_bytes * gm.repeats, aligned, 0, sectors,
            sectors, service, gm.pipe, l2_bypass=bypass,
        ),)
        read, write = (service, 0) if gm.direction == "read" else (0, service)
    resources = work.resources
    vector = resources.get("vector", 0)
    total = ResourceWorkTerms(
        aic_flops=tuple(sorted(work.matrix.items())), aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=resources.get("mte1", 0), mte2_aic_bytes=resources.get("mte2_aic", 0),
        mte2_aiv_bytes=resources.get("mte2_aiv", 0), mte3_bytes=resources.get("mte3", 0),
        fixpipe_bytes=resources.get("fixpipe", 0), hbm_read_bytes=read, hbm_write_bytes=write,
    )
    stage_work = total
    if gm is not None:
        # The directional access supplies the copy pipe and DRAM service to the scheduler.
        stage_work = replace(total, **{f"{gm.pipe}_bytes": 0})
    pipes = tuple(pipe for pipe, amount in (
        ("aic", total.total_aic_flops), ("aiv", vector), ("mte1", total.mte1_bytes),
        ("mte2_aic", total.mte2_aic_bytes), ("mte2_aiv", total.mte2_aiv_bytes),
        ("mte3", total.mte3_bytes), ("fixpipe", total.fixpipe_bytes),
    ) if amount)
    caps = (PipeCapTerm("fixpipe", fixpipe_rate / 1000),) if total.fixpipe_bytes and fixpipe_rate else ()
    return LeafStageSpec(name, stage_work, caps=caps,
                         placement=tuple(PipePlacement(pipe, (demand.owner,)) for pipe in pipes),
                         hbm_accesses=access), total


def _leaf_wave(chunk: _Chunk, arch: DieMicroarchSpec, die: int, fixpipe_rate: float | None,
               wave_id: int, *, reuse_cq: bool):
    stages = []
    edges = []
    totals = []
    cq_reads = []
    for phase in chunk.phases:
        names = []
        for demand_id, demand in enumerate(phase.demands):
            stage, work = _leaf_stage(f"{phase.name}:{demand_id}", demand, arch, die, fixpipe_rate)
            gm = demand.gm_transfer
            if reuse_cq and phase.name == "cq_norm_mte2_aiv" and gm is not None and gm.tensor == "cq_norm":
                cq_reads.append((len(stages), len(totals)))
            stages.append(stage)
            names.append(stage.stage_id)
            edges.extend(SyncEdge(dep, stage.stage_id) for dep in phase.after)
            totals.append((stage, work, chunk.count))
        stages.append(LeafStageSpec(phase.name))
        edges.extend(SyncEdge(dep, phase.name) for dep in (names or phase.after))
    # Split-N BF16 writes the complete Cq slab before any normalization read.
    # A line-rounded upper bound for the entire batch proves retention without
    # inferring aliases between unrelated workloads or between wave iterations.
    sector_line_ratio = ceil_div(arch.l2_line_bytes, arch.l2_sector_bytes)
    working_set = sum(access.sector_bytes * sector_line_ratio for stage in stages for access in stage.hbm_accesses)
    if cq_reads and working_set <= arch.l2_bytes * arch.l2_effective_fraction:
        for stage_idx, total_idx in cq_reads:
            stage = stages[stage_idx]
            access, = stage.hbm_accesses
            hit = replace(access, hit_bytes=access.sector_bytes, miss_bytes=0, dram_service_bytes=0)
            stage = replace(stage, work=replace(stage.work, hbm_read_bytes=0), hbm_accesses=(hit,))
            _, work, count = totals[total_idx]
            stages[stage_idx] = stage
            totals[total_idx] = (stage, replace(work, hbm_read_bytes=0, l2_bytes=hit.hit_bytes), count)
    phase = WavePhaseSpec("step_batch", tuple(stages), tuple(edges), chunk.count)
    return TileWaveSpec(wave_id, (0,), (phase,), slots_depth=1), totals


def _leaf_totals(runs: list[tuple[LeafStageSpec, ResourceWorkTerms, int]]) -> ResourceWorkTerms:
    cube = {}
    for _, work, count in runs:
        for precision, amount in work.aic_flops:
            cube[precision] = cube.get(precision, 0) + amount * count
    vector = sum(work.total_aiv_ops * count for _, work, count in runs)
    return ResourceWorkTerms(
        aic_flops=tuple(sorted(cube.items())), aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=sum(work.mte1_bytes * count for _, work, count in runs),
        mte2_aic_bytes=sum(work.mte2_aic_bytes * count for _, work, count in runs),
        mte2_aiv_bytes=sum(work.mte2_aiv_bytes * count for _, work, count in runs),
        mte3_bytes=sum(work.mte3_bytes * count for _, work, count in runs),
        fixpipe_bytes=sum(work.fixpipe_bytes * count for _, work, count in runs),
        hbm_read_bytes=sum(work.hbm_read_bytes * count for _, work, count in runs),
        hbm_write_bytes=sum(work.hbm_write_bytes * count for _, work, count in runs),
        l2_bytes=sum(work.l2_bytes * count for _, work, count in runs),
    )


@dataclass(frozen=True, slots=True)
class MlaPrologLeaf:
    """Lower admitted CANN MLA prolog into the shared split-N/split-M phase graph."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = op.spec
        arch = hw.microarch
        if spec.kind != "attention" or arch is None:
            raise ValueError("mla_prolog_requires_attention_spec_and_microarchitecture")
        c = _physical_prolog(op, spec, hw)
        if op.hccl_group is not None:
            raise ValueError("mla_prolog_requires_rank_local_binding")
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        aics = stream.aic_core_partition or tuple(range(arch.aic_count))
        aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        split_m = uses_split_m(c)
        groups = [(c.tokens, aics, aivs)]
        if split_m:
            if len(aivs) != 2 * len(aics):
                raise ValueError("mla_prolog_split_m_requires_paired_aivs")
            groups = [(rows, (owner,), aivs[2 * index:2 * index + 2])
                      for index, (owner, rows) in enumerate(zip(aics, _parts(c.tokens, len(aics)), strict=True))]
        alignment = 32
        scale_slot = c.per_token_quant and _dequant_opt_enabled(c)
        rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
        if rate is not None and arch.nominal_clock_hz:
            rate *= arch.clock_hz / arch.nominal_clock_hz
        reuse_cq = (c.weight_quant_mode == WEIGHT_QUANT_BF16 and arch.l2_bytes > 0
                    and dict(arch.pipe_rates_per_s).get("l2", 0) > 0)
        spans = tuple((q, kv, start, 0, False) for (q, kv), start in
                      zip(spec.sequences, accumulate((0, *(q for q, _ in spec.sequences))), strict=False))
        branches = []
        runs = []
        workspace = 0
        start = 0
        for rows, cube, vector in groups:
            if not rows:
                continue
            batch = min(rows, step_batch(c))
            full, tail = divmod(rows, batch)
            chunks = (_token_chunks(spans, start, rows, batch) if spans else
                      ((batch, full, ()), (tail, int(bool(tail)), ())))
            lowers = tuple(_ChunkGraph(
                c, size, cube, vector, False, alignment, [],
                cq_scale_slot_rows=batch if scale_slot else 0, token_runs=addresses,
                split_m=split_m, step_rows=batch,
            ).lower(count) for size, count, addresses in chunks if count)
            workspace += max(chunk.workspace_bytes for chunk in lowers)
            # A separate wave per run avoids the phase descriptor limit for ragged BSH.
            waves = []
            for chunk_id, chunk in enumerate(lowers):
                wave, totals = _leaf_wave(chunk, arch, op.occurrence_key[2], rate, chunk_id, reuse_cq=reuse_cq)
                waves.append(wave)
                runs.extend(totals)
            branches.append(ParallelBranchSpec(f"split_{len(branches)}", op.stream_id, tile_waves=tuple(waves)))
            start += rows
        total = _leaf_totals(runs)
        miss = sum(access.miss_bytes * count for stage, _, count in runs for access in stage.hbm_accesses)
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, workspace),
            l2_hit_bytes=int(total.l2_bytes), l2_miss_bytes=miss,
            hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
        )
        cube_cut = sum(amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in total.aic_flops)
        vector_cut = total.vector_time_us(dict(hw.vector_peaks_tflops))
        read = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm_cut = max(read + arch.hbm_rw_alpha * write, write + arch.hbm_rw_alpha * read)
        fixpipe_rate = dict(arch.pipe_rates_per_s).get("fixpipe")
        fixpipe_cut = total.fixpipe_bytes * 1e6 / fixpipe_rate if fixpipe_rate else 0.0
        compute_cut = max(cube_cut, vector_cut, fixpipe_cut)
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX", op.capture_eligibility or CaptureEligibility(False, op.capture_mode, "device_kernel"),
            TheoreticalLowerBound(compute_cut, hbm_cut, 0.0, l_star_us=max(compute_cut, hbm_cut)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref or SOURCE_REF.relative_path,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "parallel_branches" if branches else "dag",
            total, lineage, stream, emitted_ports=op.output_ports, branches=tuple(branches),
            memory_delta=memory, use_c11_wave_accel=bool(branches), useful_flops=tuple(sorted(_logical_matrix(c).items())),
            hbm_bus_policy="coupled_directional" if arch.l2_bytes else "l2_bypass",
        )


MLA_PROLOG_LEAF = LeafKernelDescriptor(
    FAMILY, frozenset({"attention"}), frozenset({"vllm_ascend_mla_prolog_v3", "vllm_ascend_mla_prolog_v4"}),
    MlaPrologLeaf(), declared_feature_flags=frozenset({"mla_prolog_fusion"}),
    supports_periodic_waves=True, upstream_sources=(SOURCE_REF.relative_path,),
)
