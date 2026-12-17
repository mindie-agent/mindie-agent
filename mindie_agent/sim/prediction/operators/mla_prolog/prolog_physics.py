# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MLA prolog geometry, transfer accounting, and phase wave construction."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Final, Literal

from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, StridedColdSurfacePoint
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import MLA_PROLOG_ROTARY_PASSES
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_load_cap
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import (
    Work,
    operator_choice,
)

_SCATTER_CACHE_SIGNATURE = lookup_abi_signature(name="ScatterPaKvCache")
if _SCATTER_CACHE_SIGNATURE is None:
    raise ModelingError("scatter_cache_abi_signature_missing")
SCATTER_CACHE_ABI = _SCATTER_CACHE_SIGNATURE.abi_id


HOST_ADAPTER_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/attention/sfa_v1.py",
    source_sha256="058aeb723a4ef3cdb0e07a5fc0180ec53f8227f62d98710144ecffb9cc66678f",
)


HOST_ADAPTER_REPOSITORY = HOST_ADAPTER_SOURCE.repository.rsplit("/", 1)[-1]


FRACTAL_MN = 16
FRACTAL_K_BF16 = 16
FRACTAL_K_BYTE = 32
BF16_BYTES = 2
FP32_BYTES = 4
MX_GROUP_SIZE = 32
GM_TRANSFER_ALIGNMENT_BYTES: Final = 32


def ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _align(value: int, multiple: int) -> int:
    return ceil_div(value, multiple) * multiple


def fractal_issues(m: int, n: int, k: int, k0: int) -> tuple[int, int]:
    """Return the issue count and corresponding issued FLOPs."""
    if min(m, n, k) < 0 or k0 not in {FRACTAL_K_BF16, FRACTAL_K_BYTE}:
        raise ModelingError("mla_prolog_invalid_fractal_geometry")
    issues = ceil_div(m, FRACTAL_MN) * ceil_div(n, FRACTAL_MN) * ceil_div(k, k0)
    return issues, 2 * issues * FRACTAL_MN * FRACTAL_MN * k0


def _plane(rows: int, width: int, *, stride: int | None = None, offset: int = 0) -> AddressRun:
    return AddressRun(offset, rows, width, width if stride is None else stride)


def _token_chunks(
    spans: tuple[tuple[int, int, int, int, bool], ...], start: int, rows: int, tile: int,
) -> Iterator[tuple[int, int, tuple[tuple[int, int], ...]]]:
    """Keep the host's logical step batch while forming physical X runs."""
    logical = 0
    runs: list[tuple[int, int, int]] = []
    for q, _, physical, _, _ in spans:
        if q:
            if runs and runs[-1][2] + logical - runs[-1][0] == physical:
                begin, _, physical = runs.pop()
            else:
                begin = logical
            runs.append((begin, logical + q, physical))
            logical += q
    stop = start + rows
    cursor = 0
    while start < stop:
        size = min(stop - start, tile)
        while runs[cursor][1] <= start:
            cursor += 1
        begin, end, physical = runs[cursor]
        addresses: tuple[tuple[int, int], ...]
        if end >= start + size:
            repeats = max(1, (min(end, stop) - start) // tile)
            addresses = ((physical + start - begin, size),)
        else:
            repeats = 1
            split_addresses: list[tuple[int, int]] = []
            for index in range(cursor, len(runs)):
                lo, hi, base = runs[index]
                if lo >= start + size:
                    break
                first = max(start, lo)
                split_addresses.append((base + first - lo, min(start + size, hi) - first))
            addresses = tuple(split_addresses)
        yield size, repeats, addresses
        start += size * repeats


def _parts(size: int, count: int) -> tuple[int, ...]:
    base, large = divmod(size, count)
    return tuple(base + (owner < large) for owner in range(count))


def _dual_rows(rows: int) -> tuple[int, int]:
    first = min(rows, _align(rows, FRACTAL_MN) // 2)
    return first, rows - first


def _activation(width: int, dtype: str) -> int:
    if dtype == "bf16":
        return width * BF16_BYTES
    if dtype == "int8":
        return width + FP32_BYTES
    return width + 2 * ceil_div(width, 2 * MX_GROUP_SIZE)


def _weight(n: int, k: int, dtype: str, k0: int) -> tuple[AddressRun, ...]:
    size = BF16_BYTES if dtype == "bf16" else 1
    payload = _plane(_align(n, FRACTAL_MN), _align(k, k0) * size)
    if dtype == "bf16":
        return (payload,)
    scales = FP32_BYTES if dtype == DTypeCode.INT8 else 2 * ceil_div(k, 2 * MX_GROUP_SIZE)
    return payload, _plane(n, scales)


@dataclass(frozen=True, slots=True)
class _TransferOperand:
    backing: str
    runs: tuple[AddressRun, ...]
    port: Slot[PortName] = EMPTY_SLOT
    logical_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class _GmAllocation:
    plan: AddressRunPlan
    port: Slot[PortName]
    logical_bytes: int
    backing: str = ""


@dataclass(frozen=True, slots=True)
class _GmTransfer:
    tensor: str
    direction: Literal["read", "write"]
    pipe: Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"]
    allocations: tuple[_GmAllocation, ...]
    repeats: int = 1


@dataclass(frozen=True, slots=True)
class _DemandCounter:
    name: str
    value: int | str


@dataclass(frozen=True, slots=True)
class _MatrixPanel:
    rows: int
    cols: int
    reduction: int
    heads: int
    dtype: ComputePrecision
    l0a_bytes: int
    l0b_bytes: int
    scale_bytes: int


@dataclass(frozen=True, slots=True)
class _DemandFields:
    owner: int
    axis: str
    work: Work
    audit_entries: tuple[_DemandCounter, ...] = ()
    gm_transfer: _GmTransfer | None = None
    rmsnorm_rows: int = 0
    rmsnorm_width: int = 0
    panel: Slot[_MatrixPanel] = EMPTY_SLOT


class _Demand(_DemandFields):
    __slots__ = ()

    def __init__(
        self, owner: int, axis: str, work: Work, audit: tuple[tuple[str, int | str], ...] | None = None,
        gm_transfer: _GmTransfer | None = None, rmsnorm_rows: int = 0, rmsnorm_width: int = 0,
        *, audit_entries: tuple[_DemandCounter, ...] = (), panel: Slot[_MatrixPanel] = EMPTY_SLOT,
    ) -> None:
        entries = audit_entries if audit is None else tuple(_DemandCounter(key, value) for key, value in audit)
        super().__init__(owner, axis, work, entries, gm_transfer, rmsnorm_rows, rmsnorm_width, panel)

    @property
    def audit(self) -> tuple[tuple[str, int | str], ...]:
        return tuple((entry.name, entry.value) for entry in self.audit_entries)


def _transfer_operands(
    owner: int, axis: str, pipe: Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"], tensor: str,
    allocations: tuple[_TransferOperand, ...],
    *, write: bool = False, gm: bool = True, l2: bool = False, alignment: int | None = None,
) -> _Demand:
    """Account for distinct backing allocations without aliasing their offset-0 spans."""
    aligned = 0
    sectors = 0
    total_logical = 0
    address_plans = []
    direction: Literal["read", "write"] = "write" if write else "read"
    for operand in allocations:
        if not operand.runs:
            continue
        addresses = (AddressRunPlan(operand.runs) if alignment is None
                     else AddressRunPlan(operand.runs, alignment_bytes=alignment))
        run_logical = sum(run.rows * run.row_bytes for run in operand.runs)
        pattern = MemoryAccessPattern(
            f"{tensor}:{operand.backing}", 0, 0, owner, direction, pipe, run_logical, addresses,
        )
        logical = pattern.logical_bytes if operand.logical_bytes is None else operand.logical_bytes
        total_logical += logical
        aligned += addresses.aligned_copy_bytes()
        if gm:
            address_plans.append(_GmAllocation(addresses, operand.port, logical, operand.backing))
            sectors += addresses.dram_sector_and_service()[0]
    work: dict[str, float] = {pipe: aligned}
    if gm:
        work["hbm"] = sectors
        if l2:
            work["l2"] = sectors
    return _Demand(owner, axis, Work(resources=work), (
        ("tensor", tensor), ("logical_bytes", total_logical),
        ("aligned_bytes", aligned), ("sector_bytes", sectors),
    ), _GmTransfer(tensor, direction, pipe, tuple(address_plans)) if gm else None)


def _transfer(
    owner: int, axis: str, pipe: Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"], tensor: str, *runs: AddressRun,
    write: bool = False, gm: bool = True, l2: bool = False, alignment: int | None = None,
    logical_bytes: int | None = None, operand_port: Slot[PortName] = EMPTY_SLOT,
) -> _Demand:
    return _transfer_operands(
        owner, axis, pipe, tensor, (_TransferOperand("data", runs, operand_port, logical_bytes),),
        write=write, gm=gm, l2=l2, alignment=alignment,
    )


@dataclass(frozen=True, slots=True)
class _Phase:
    name: str
    after: tuple[str, ...]
    demands: tuple[_Demand, ...]


def _repeat_demand(demand: _Demand, count: int) -> _Demand:
    counters = {"logical_bytes", "aligned_bytes", "sector_bytes", "logical_flops", "fractal_issues", "issued_flops"}
    audit = tuple(
        replace(entry, value=entry.value * count) if entry.name in counters else entry
        for entry in demand.audit_entries
    )
    gm = demand.gm_transfer
    return replace(demand, work=demand.work.scaled(count), audit_entries=audit,
                   gm_transfer=replace(gm, repeats=gm.repeats * count) if gm else None)


@dataclass(frozen=True, slots=True)
class _Chunk:
    count: int
    phases: tuple[_Phase, ...]
    workspace_bytes: int
    qb_ub_slots: tuple[tuple[int, int], ...] = ()
    stream_heads: bool = False


ABI_DSL = "tilelang_dsl.attn_prologue"
ABI_MLAPO = "aclnnMlaPreprocess"
_FLOPS_PER_TFLOP = 1e12
_MX_QA_BASE_N = 64
_MX_QCQR_BASE_N = 128

WEIGHT_QUANT_BF16 = 0
WEIGHT_QUANT_INT8 = 2
WEIGHT_QUANT_MXFP8 = 3
WEIGHT_QUANT_FP8 = 4
SUPPORTED_WEIGHT_MODES = frozenset({WEIGHT_QUANT_BF16, WEIGHT_QUANT_INT8, WEIGHT_QUANT_MXFP8})
KV_QUANT_NONE = 0
KV_QUANT_PER_TENSOR = 1
KV_QUANT_PER_TILE = 3
SUPPORTED_KV_MODES = frozenset({KV_QUANT_NONE, KV_QUANT_PER_TENSOR, KV_QUANT_PER_TILE})
PRECISIONS: dict[int, ComputePrecision] = {
    WEIGHT_QUANT_BF16: "bf16", WEIGHT_QUANT_INT8: "int8",
    WEIGHT_QUANT_MXFP8: "mxfp8", WEIGHT_QUANT_FP8: "fp8_e4m3",
}
INT32_BYTES = 4


# Cq and Ckv/Kr follow X_T, and Qc/Qr follows W_T. The governed full-quant
# contracts use matching X_T and W_T. Arch22 admits BF16 and INT8 only.
MATMUL_OUTPUT_BYTES = {"bf16": BF16_BYTES, "int8": INT32_BYTES, "fp8_e4m3": FP32_BYTES, "mxfp8": FP32_BYTES}
DEFAULT_KV_LORA_RANK = 512
DEFAULT_QK_ROPE_DIM = 64
PAGED_CACHE_MODES = frozenset({"PA_BSND", "PA_NZ", "PA_BLK_BSND", "PA_BLK_NZ"})
SPLIT_M_MIN_TOKENS = 8192
SPLIT_M_HIDDEN_SIZES = frozenset({7168, 7680})
SPLIT_M_HEADS = 128
SLOT_INDEX_BYTES = 8
C8_BLOCK_SIZE = 128
RMSNORM_OPS_PER_ELEM = 5
MX_QUANT_OPS_PER_ELEM = 4
C8_QUANT_OPS_PER_ELEM = 4
ROPE_OPS_PER_ELEM = MLA_PROLOG_ROTARY_PASSES
COMPENSATED_SUM_OPS_PER_ELEM = 4
MATRIX_N_MIN = 64
KV_FIXED_N_MIN_AIC = 9
GROUP_COMPUTE_MIN_HEADS = 8
CQ_SCALE_SLOT_BYTES = 32
DEFAULT_STEP_BATCH = 128
WAVE_STEP_BATCH = 64
HIGH_THROUGHPUT_NOPE_WIDTH = 128
NATIVE_SUPPORTED_HIDDEN_SIZES: frozenset[int] = frozenset({
    1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192,
})
NATIVE_SUPPORTED_Q_LORA_RANKS: frozenset[int] = frozenset({1536, 2048})
NATIVE_SUPPORTED_NOPE_DIMS: frozenset[int] = frozenset({128, 192})
NATIVE_NO_ROPE_NOPE_DIM = 256
NATIVE_MAX_HEADS = 128
NS_PER_MS = 1_000_000
MS_PER_SECOND = 1_000


# Arch35 MmCq/MmCkvKr/MmQcQr/MmQnParamInit and MatmulL0.
A5_PROJECTION_BASE_N = 128
A5_PROJECTION_BASE_K_BYTES = 256
A5_QCQR_BASE_K_BYTES = 128
A5_QCQR_WIDE_BASE_N = 256
A5_QCQR_WIDE_MAX_ROWS = 64
A5_QN_NARROW_K = 64
A5_QN_BASE_K = 128
A5_LOAD_DATA_OPS_PER_TILE = 2
A5_L0_RELEASE_FLAGS_PER_TILE = 2
A5_PROJECTION_L1_K_STEPS = 4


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
    qa_split_parts: int = 1
    kva_width: int = 0

    @property
    def is_dsl(self) -> bool:
        return self.abi == ABI_DSL

    @property
    def precision(self) -> ComputePrecision:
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


_Product = tuple[str, int, int, int, ComputePrecision]


def _products(c: PrologContract) -> tuple[_Product, ...]:
    """Name, output width, reduction width, independent groups, precision."""
    rope, heads = c.qk_rope_head_dim, c.num_heads
    kv_width = c.dsl_d_width if c.is_dsl else c.kv_lora_rank + rope
    q_width = c.dsl_d_width if c.is_dsl else c.qk_nope_head_dim + rope
    if c.abi == ABI_MLAPO:
        return (
            ("mm1_wdqkv", c.q_lora_rank + kv_width, c.hidden_size, 1, c.precision),
            ("mm2_wuq", heads * q_width, c.q_lora_rank, 1, c.precision),
            ("mm3_wuk", c.kv_lora_rank, c.qk_nope_head_dim, heads, "bf16"),
        )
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


def _logical_matrix(c: PrologContract) -> dict[ComputePrecision, int]:
    matrix: dict[ComputePrecision, int] = {}
    for _, n, k, groups, dtype in _products(c):
        matrix[dtype] = matrix.get(dtype, 0) + 2 * c.tokens * n * k * groups
    return {dtype: flops for dtype, flops in matrix.items() if flops}


def native_contract_supported(c: PrologContract) -> tuple[bool, str]:
    """Validate CANN 9.3 ACLNN V3/V4 shape and quant-mode joint predicates."""
    if c.hidden_size not in NATIVE_SUPPORTED_HIDDEN_SIZES:
        return False, f"unsupported_hidden_size:{c.hidden_size}"
    if not (1 <= c.num_heads <= NATIVE_MAX_HEADS):
        return False, f"unsupported_num_heads:{c.num_heads}"
    if c.q_lora_rank not in NATIVE_SUPPORTED_Q_LORA_RANKS:
        return False, f"unsupported_q_lora_rank:{c.q_lora_rank}"
    if c.kv_lora_rank != DEFAULT_KV_LORA_RANK:
        return False, f"unsupported_kv_lora_rank:{c.kv_lora_rank}"
    if c.qk_rope_head_dim == DEFAULT_QK_ROPE_DIM:
        if c.qk_nope_head_dim not in NATIVE_SUPPORTED_NOPE_DIMS:
            return False, f"unsupported_qk_nope_head_dim:{c.qk_nope_head_dim}"
    elif c.qk_rope_head_dim == 0 and not c.do_rope:
        if c.qk_nope_head_dim != NATIVE_NO_ROPE_NOPE_DIM:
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


def _dequant_opt_enabled(c: PrologContract) -> bool:
    """CANN enableDequantOpt_ predicate (mla_prolog_tiling.cpp:585-592)."""
    return (
        c.weight_quant_mode in {WEIGHT_QUANT_MXFP8, WEIGHT_QUANT_FP8}
        or (c.weight_quant_mode == WEIGHT_QUANT_INT8 and c.num_heads >= GROUP_COMPUTE_MIN_HEADS)
    )


def _native_workspace_bytes(c: PrologContract, step_rows: int, *, split_m: bool) -> int:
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


_CQ_REUSE_WINDOW = frozenset({
    "mm1_cq_fixpipe_gm", "mm2_ckv_kr_mte2_aic", "mm2_ckv_kr_fixpipe_gm", "cq_norm_mte2_aiv",
    "cq_norm_mte3_gm", "cq_scale_mte3_gm", "cq_scale_mte2_aiv", "kv_cache_mte2_aiv", "kv_cache_mte3_gm", "dequant1_mte3_gm",
})
_CQ_ACT_CONSUMERS = frozenset({"mm3_qc_qr_mte2_aic", "mm2_wuq_mte2_aic"})
_CQ_HIT_ALL, _CQ_HIT_ACT, _SHARED_BACKINGS = frozenset({"*"}), frozenset({"act"}), frozenset({"weight", "weight_scale"})


def _cq_window_fits_l2(chunk: _Chunk, arch: DieMicroarchSpec, concurrent_branches: int) -> bool:
    """Return whether the mm1->cq_norm->mm3 c_q reuse window fits in effective L2."""
    if not arch.l2_bytes:
        return False
    sector = Slot.of(arch.l2_sector_bytes)
    shared = private = 0
    for phase in chunk.phases:
        if phase.name not in _CQ_REUSE_WINDOW:
            continue
        for demand in phase.demands:
            if (gm := demand.gm_transfer) is None:
                continue
            is_param = gm.tensor.endswith("_params")
            for alloc in gm.allocations:
                sectors, _ = replace(alloc.plan, sector_bytes=sector, hbm_burst_granule_bytes=arch.hbm_burst_granule_bytes).dram_sector_and_service()
                footprint = _align(sectors * gm.repeats, arch.l2_line_bytes)
                if is_param or alloc.backing in _SHARED_BACKINGS:
                    shared += footprint
                else:
                    private += footprint
    return shared + private * concurrent_branches <= arch.l2_bytes * arch.l2_effective_fraction


def _leaf_stage(
    name: str, demand: _Demand, arch: DieMicroarchSpec, die: int, rates: _LeafRates,
    *, matrix_owners: int, l2_hit_backings: frozenset[str] = frozenset(),
) -> tuple[LeafStageSpec, ResourceWorkTerms]:
    work, gm = demand.work, demand.gm_transfer
    access: tuple[DirectionalHbmAccess, ...] = ()
    read = write = l2_hit = 0.0
    if gm is not None:
        bypass = not arch.l2_bytes
        totals: dict[tuple[Slot[PortName], bool], tuple[int, int, int, float]] = {}
        for allocation in gm.allocations:
            plan = replace(
                allocation.plan, sector_bytes=Slot.of(arch.hbm_burst_granule_bytes if bypass else arch.l2_sector_bytes),
                hbm_burst_granule_bytes=arch.hbm_burst_granule_bytes,
            )
            sectors, service = plan.dram_sector_and_service()
            key = (allocation.port, (not bypass) and (allocation.backing in l2_hit_backings or "*" in l2_hit_backings))
            logical, aligned, misses, dram = (0, 0, 0, 0.0)
            if key in totals:
                logical, aligned, misses, dram = totals[key]
            totals[key] = (logical + allocation.logical_bytes, aligned + plan.aligned_copy_bytes(), misses + sectors, dram + service)
        access = tuple(DirectionalHbmAccess(
            die, gm.direction, logical * gm.repeats, aligned * gm.repeats,
            sectors * gm.repeats if is_hit else 0, 0 if is_hit else sectors * gm.repeats,
            sectors * gm.repeats, 0 if is_hit else round(service * gm.repeats),
            gm.pipe, l2_bypass=bypass, operand_port=port,
        ) for (port, is_hit), (logical, aligned, sectors, service) in totals.items())
        service, l2_hit = sum(item.dram_service_bytes for item in access), float(sum(item.hit_bytes for item in access))
        read, write = (service, 0.0) if gm.direction == "read" else (0.0, service)
    resources = work.resources
    vector = resources.get("vector", 0)
    total = ResourceWorkTerms(
        aic_flops=tuple(
            (operator_choice(dtype, tuple(PRECISIONS.values())), flops)
            for dtype, flops in sorted(work.matrix.items())
        ),
        aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=resources.get("mte1", 0), mte2_aic_bytes=resources.get("mte2_aic", 0),
        mte2_aiv_bytes=resources.get("mte2_aiv", 0), mte3_bytes=resources.get("mte3", 0),
        fixpipe_bytes=resources.get("fixpipe", 0), hbm_read_bytes=read, hbm_write_bytes=write, l2_bytes=l2_hit,
    )
    stage_work = total
    if gm is not None:
        # The directional access supplies the copy pipe, L2 hit, and DRAM service to the scheduler.
        stage_work = replace(
            total, mte2_aic_bytes=0 if gm.pipe == "mte2_aic" else total.mte2_aic_bytes,
            mte2_aiv_bytes=0 if gm.pipe == "mte2_aiv" else total.mte2_aiv_bytes,
            mte3_bytes=0 if gm.pipe == "mte3" else total.mte3_bytes,
            fixpipe_bytes=0 if gm.pipe == "fixpipe" else total.fixpipe_bytes,
            l2_bytes=0,
        )
    pipe_work: tuple[tuple[PipeName, float], ...] = (
        ("aic", total.total_aic_flops), ("aiv", vector), ("mte1", total.mte1_bytes),
        ("mte2_aic", total.mte2_aic_bytes), ("mte2_aiv", total.mte2_aiv_bytes),
        ("mte3", total.mte3_bytes), ("fixpipe", total.fixpipe_bytes),
    )
    pipes = tuple(pipe for pipe, amount in pipe_work if amount)
    caps = tuple(cap for cap in rates.copy_caps if cap.pipe in pipes)
    if total.mte1_bytes:
        panel = demand.panel.value
        cap = matrix_load_cap(rates.hardware, arch, 1, a_bytes=panel.l0a_bytes, b_bytes=panel.l0b_bytes,
                              transpose_b=True, scale_bytes=panel.scale_bytes, native_mx=panel.dtype == DTypeCode.MXFP8.value)
        caps = tuple(term for term in caps if term.pipe != "mte1") + (cap,)
    if gm is not None:
        cold_bw = rates.cold_matrix_bw(gm, demand, matrix_owners, bypass) if gm.pipe == "mte2_aic" else None
        if cold_bw is not None:
            hot = next((cap.max_rate for cap in rates.copy_caps if cap.pipe == "mte2_aic"), float("inf"))
            cold = PipeCapTerm("mte2_aic", min(hot, cold_bw / (matrix_owners * MS_PER_SECOND)), "per_aic")
            caps = tuple(cap for cap in caps if cap.pipe != gm.pipe) + (cold,)
        hbm = rates.hbm_read if gm.direction == "read" else rates.hbm_write
        if cold_bw is not None and gm.direction == "read":
            hbm = cold_bw if hbm is None else min(hbm, cold_bw)
        if hbm is not None:
            pipe: PipeName = "hbm_r" if gm.direction == "read" else "hbm_w"
            caps += (PipeCapTerm(pipe, hbm / MS_PER_SECOND),)
    if work.matrix:
        dtype, = work.matrix
        if (cube := rates.cube_cap(dtype)) is not None:
            caps += (cube,)
    if vector and (vector_cap := rates.vector_cap(demand, vector)) is not None:
        caps += (vector_cap,)
    return LeafStageSpec(name, stage_work, caps=caps,
                         placement=tuple(PipePlacement(pipe, (demand.owner,)) for pipe in pipes),
                         hbm_accesses=access), total


@dataclass(frozen=True, slots=True)
class _LeafRates:
    copy_caps: tuple[PipeCapTerm, ...]
    alu: float | None
    reduce: float | None
    sfu: float | None
    hardware: ResolvedHardwareEnv
    hbm_read: float | None
    hbm_write: float | None
    load_setup_ns: float
    flag_ns: float
    paired_ns: float
    vector_barrier_ns: float
    cube_barrier_ns: float
    vector_load_ns: float
    vector_store_ns: float
    fixpipe_flag_ns: float

    @classmethod
    def from_hardware(cls, hw: ResolvedHardwareEnv) -> _LeafRates:
        # Resolved primitive bands already incorporate the observed clock.
        def measured_band(primitive: PrimitiveId, metric: str) -> float | None:
            band = hw.primitive_band(primitive, metric)
            return band.value if band.found else None

        measured: tuple[tuple[PipeName, float | None, Literal["per_aic", "per_aiv"]], ...] = (
            ("mte1", measured_band("P02_load_data", "l1_to_l0a_bytes_per_s_per_aic"), "per_aic"),
            ("mte2_aic", measured_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core"), "per_aic"),
            ("mte2_aiv", measured_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core"), "per_aiv"),
            ("fixpipe", measured_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic"), "per_aic"),
            ("mte3", measured_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv"), "per_aiv"),
        )
        latencies: tuple[tuple[PrimitiveId, str], ...] = (
            ("P02_load_data", "setup_ns"), ("P12_intracore_flag", "flag_ns"),
            ("P13_crosscore_sync", "mode2_paired_ns"), ("P13_crosscore_sync", "mode0_aiv_barrier_ns"),
            ("P13_crosscore_sync", "mode0_aic_barrier_ns"), ("P12_intracore_flag", "flag_mte2_v_ns"),
            ("P12_intracore_flag", "flag_v_mte3_ns"), ("P12_intracore_flag", "flag_m_fix_ns"),
        )
        return cls(
            tuple(PipeCapTerm(pipe, rate / MS_PER_SECOND, rate_scope=scope)
                  for pipe, rate, scope in measured if rate is not None),
            measured_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv"),
            measured_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv"),
            measured_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv"),
            hw, measured_band("P01_datacopy", "hbm_read_bytes_per_s"), measured_band("P01_datacopy", "hbm_write_bytes_per_s"),
            *(hw.primitive_band(prim, metric).value_or(0.0) for prim, metric in latencies),
        )

    def cube_cap(self, dtype: str) -> PipeCapTerm | None:
        band = self.hardware.primitive_band("P06_mmad", "cube_only_rate", mode=dtype)
        if not band.found:
            return None
        # The engine schedules normalized chip time. Each demand already
        # owns one Cube, and P06 carries FLOP/s for this single core.
        chip = self.hardware.native_cube_peak_tflops(dtype) * _FLOPS_PER_TFLOP
        return PipeCapTerm("aic", band.value / chip)

    def cold_matrix_bw(self, gm: _GmTransfer, demand: _Demand, owners: int, bypass: bool) -> float | None:
        cold_lookup = self.hardware.cold_aic_hbm_bw(owners)
        if not cold_lookup.found and self.hbm_read is None:
            return None
        panel = demand.panel.value
        k, rows, dtype = panel.reduction, panel.rows, panel.dtype
        _, base_k, steps = _a5_matrix_tile(gm.tensor, rows, k, dtype)
        element_bytes = BF16_BYTES if dtype == "bf16" else 1
        # NZ weight panels transfer one C0 group per burst, separated by full K.
        # P01's nearest sampled row/stride supplies the cold copy ceiling.
        c0 = FRACTAL_K_BF16 if dtype == "bf16" else FRACTAL_K_BYTE
        row_bytes = min(k, base_k * steps) * c0 * element_bytes
        stride_bytes = k * c0 * element_bytes
        points = (p for p in self.hardware.primitive_binding.strided_cold_surface if p.l2_cached != bypass)
        def distance(point: StridedColdSurfacePoint) -> tuple[int, int]:
            return abs(point.row_bytes - row_bytes), abs(point.stride_bytes - stride_bytes)

        point = min(points, key=distance, default=None) if row_bytes < stride_bytes else None
        cold = cold_lookup.value if cold_lookup.found else float(self.hbm_read or 0.0)
        return min(cold, point.bps_p50) if point is not None else cold

    def vector_cap(self, demand: _Demand, ops: float) -> PipeCapTerm | None:
        if self.alu is None:
            return None
        rows, width = demand.rmsnorm_rows, demand.rmsnorm_width
        reduction_ops = rows * (width - 1) if self.reduce is not None and rows else 0
        sfu_ops = rows if self.sfu is not None else 0
        # Per row, reduction of squared values precedes reciprocal square root.
        # Charge these instructions at their own rates within the AIV stage.
        seconds = (ops - reduction_ops - sfu_ops) / self.alu
        if self.reduce is not None:
            seconds += reduction_ops / self.reduce
        if self.sfu is not None:
            seconds += sfu_ops / self.sfu
        return PipeCapTerm("aiv", ops / seconds / MS_PER_SECOND, rate_scope="per_aiv")

    def phase_latency_ms(self, phase: _Phase) -> float:
        name = phase.name
        latency = 0.0
        if name.endswith("_mte1"):
            # Both operands issue one LoadData and MTE1->M flag per L0 tile.
            tiles = max((_a5_l0_tiles(name.removesuffix("_mte1"), demand) for demand in phase.demands), default=0)
            latency = tiles * (
                A5_LOAD_DATA_OPS_PER_TILE * (self.load_setup_ns + self.flag_ns)
                + A5_L0_RELEASE_FLAGS_PER_TILE * self.flag_ns
            )
        elif name.endswith("_mte2_aiv"):
            latency = self.vector_load_ns
        elif name.endswith("_vector"):
            latency = self.vector_store_ns
        elif name.endswith("_cube"):
            latency = self.fixpipe_flag_ns
        return latency / NS_PER_MS


def _a5_matrix_tile(name: str, rows: int, reduction: int, dtype: str) -> tuple[int, int, int]:
    element_bytes = BF16_BYTES if dtype == "bf16" else 1
    base_n, base_k = A5_PROJECTION_BASE_N, A5_PROJECTION_BASE_K_BYTES // element_bytes
    steps = A5_PROJECTION_L1_K_STEPS
    if name == "mm1_cq" and dtype == "mxfp8":
        base_n = _MX_QA_BASE_N
    elif name == "mm3_qc_qr":
        base_k = A5_QCQR_BASE_K_BYTES // element_bytes
        if dtype == "mxfp8":
            base_n = _MX_QCQR_BASE_N
        elif rows <= A5_QCQR_WIDE_MAX_ROWS:
            base_n = A5_QCQR_WIDE_BASE_N
    elif name == "mm4_w_uk":
        base_k = A5_QN_NARROW_K if reduction > A5_QN_BASE_K and reduction % A5_QN_BASE_K else A5_QN_BASE_K
        steps = ceil_div(reduction, base_k)
    return base_n, base_k, steps


def _a5_l0_tiles(name: str, demand: _Demand) -> int:
    panel = demand.panel.value
    base_n, base_k, _ = _a5_matrix_tile(name, panel.rows, panel.reduction, panel.dtype)
    return ceil_div(panel.cols, base_n) * ceil_div(panel.reduction, base_k) * panel.heads


def _leaf_wave(chunk: _Chunk, arch: DieMicroarchSpec, die: int, rates: _LeafRates,
               wave_id: int, *, reuse_cq: bool, concurrent_branches: int = 1,
               ) -> tuple[TileWaveSpec, list[tuple[LeafStageSpec, ResourceWorkTerms, int]]]:
    stages = []
    edges = []
    totals: list[tuple[LeafStageSpec, ResourceWorkTerms, int]] = []
    cq_fits = reuse_cq and _cq_window_fits_l2(chunk, arch, concurrent_branches)
    names_present = {phase.name for phase in chunk.phases}
    cq_ready = "cq_scale_mte2_aiv" if "cq_scale_mte2_aiv" in names_present else "cq_norm_mte3_gm"
    # V3/V4 use the same physical handoffs on Arch22 and Arch35. The latter
    # has a faster paired path. MLAPO consumes both dequantized matrices.
    cross = rates.paired_ns + rates.vector_barrier_ns
    handoffs = {
        "mm1_cq_mte2_aic": ("zero_workspace_mte3_gm", rates.paired_ns),
        "cq_norm_mte2_aiv": ("mm1_cq_fixpipe_gm", cross), "kv_cache_mte2_aiv": ("mm2_ckv_kr_fixpipe_gm", cross),
        "mm3_qc_qr_mte2_aic": (cq_ready, cross), "query_rope_mte2_aiv": ("mm3_qc_qr_fixpipe_gm", rates.paired_ns),
        "qc_dequant_mte2_aiv": ("mm3_qc_qr_fixpipe_gm", rates.paired_ns),
        "mm4_w_uk_mte2_aic": (("qc_dequant_mte3_gm", rates.paired_ns) if chunk.stream_heads
                              else ("mm3_qc_qr_fixpipe_gm", rates.cube_barrier_ns)),
        "query_quant_mte2_aiv": ("mm4_w_uk_fixpipe_gm", rates.paired_ns),
        "mm1_wdqkv_mte2_aic": ("quant1_mte3_gm", cross), "dequant1_mte2_aiv": ("mm1_wdqkv_fixpipe_gm", cross),
        "mm2_wuq_mte2_aic": ("cq_norm_mte3_gm", cross), "dequant2_mte2_aiv": ("mm2_wuq_fixpipe_gm", cross),
        "mm3_wuk_mte2_aic": ("dequant2_mte3_gm", cross),
    }
    ordered = {
        "mm2_ckv_kr_mte2_aic": "mm1_cq_fixpipe_gm", "mm3_qc_qr_mte2_aic": "mm2_ckv_kr_fixpipe_gm",
        "kv_cache_mte2_aiv": "cq_norm_mte3_gm", "query_rope_mte2_aiv": "kv_cache_mte3_gm",
        "qc_dequant_mte2_aiv": "kv_cache_mte3_gm",
    }
    # After the third MMAD the two AIV sub-blocks consume and publish their
    # own head strip. MM4 can start as soon as that pair is complete.
    streamed = {
        "mm3_qc_qr_fixpipe_gm": "mm3_qc_qr_cube", "qc_dequant_mte2_aiv": "mm3_qc_qr_fixpipe_gm",
        "qc_dequant_vector": "qc_dequant_mte2_aiv", "qc_dequant_mte3_gm": "qc_dequant_vector",
        "mm4_w_uk_mte2_aic": "qc_dequant_mte3_gm", "mm4_w_uk_mte1": "mm4_w_uk_mte2_aic",
        "mm4_w_uk_cube": "mm4_w_uk_mte1",
    } if chunk.stream_heads else {}
    phase_latency = {p.name: rates.phase_latency_ms(p) for p in chunk.phases}
    for phase in chunk.phases:
        dependencies = phase.after + ((ordered[phase.name],) if ordered.get(phase.name) in names_present else ())
        local = streamed.get(phase.name)
        if local:
            dependencies = tuple(dep for dep in dependencies if dep != local)
        if phase.name in handoffs:
            src, latency = handoffs[phase.name]
            if src in dependencies and latency:
                fence = f"{phase.name}:handoff"
                stages.append(LeafStageSpec(fence, latency_ms=latency / NS_PER_MS))
                edges.append(SyncEdge(src, fence, "control"))
                dependencies = tuple(fence if dep == src else dep for dep in dependencies)
        names = []
        active_owners = len(phase.demands) * concurrent_branches
        for demand_id, demand in enumerate(phase.demands):
            gm = demand.gm_transfer
            hits = (
                _CQ_HIT_ALL if cq_fits and gm is not None and (
                    (phase.name == "cq_norm_mte2_aiv" and gm.tensor == "cq_norm")
                    or (phase.name == "cq_scale_mte2_aiv" and gm.tensor == "cq_scale")
                ) else _CQ_HIT_ACT if cq_fits and gm is not None and phase.name in _CQ_ACT_CONSUMERS else frozenset()
            )
            stage, work = _leaf_stage(f"{phase.name}:{demand_id}", demand, arch, die, rates,
                                      matrix_owners=active_owners, l2_hit_backings=hits)
            if local:
                upstream: tuple[int, ...] = (
                    (demand_id // 2,) if phase.name == "qc_dequant_mte2_aiv"
                    else (2 * demand_id, 2 * demand_id + 1) if phase.name == "mm4_w_uk_mte2_aic" else (demand_id,)
                )
                delay = phase_latency[local] + (handoffs[phase.name][1] / NS_PER_MS if phase.name in handoffs else 0.0)
                target = f"{stage.stage_id}:handoff" if delay else stage.stage_id
                if delay:
                    stages.append(LeafStageSpec(target, latency_ms=delay))
                    edges.append(SyncEdge(target, stage.stage_id, "control"))
                edges.extend(SyncEdge(f"{local}:{idx}", target) for idx in upstream)
            stages.append(stage)
            names.append(stage.stage_id)
            edges.extend(SyncEdge(dep, stage.stage_id) for dep in dependencies)
            totals.append((stage, work, chunk.count))
        stages.append(LeafStageSpec(phase.name, latency_ms=phase_latency[phase.name]))
        edges.extend(SyncEdge(dep, phase.name) for dep in (names or dependencies))
    wave_phase = WavePhaseSpec("step_batch", tuple(stages), tuple(edges), chunk.count)
    return TileWaveSpec(wave_id, (0,), (wave_phase,), slots_depth=1), totals
