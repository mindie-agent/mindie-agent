# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Lower Gated DeltaNet state transitions to typed programs for the canonical leaf registry."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from types import SimpleNamespace
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DieMicroarchSpec, DTypeCode
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    SpeculativeStepContract,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    ExtendedPipeName,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
    WorkUnit,
)
from mindie_agent.sim.ir.leaf_specs import (
    GDN_DECODE_VECTOR_LANE_ALIGNMENT as VECTOR_LANE_ALIGNMENT,
)
from mindie_agent.sim.ir.leaf_specs import (
    GdnParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    gdn_decode_token_vector_ops as token_vector_ops,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.linear_attention.fla_recurrent import (
    FlaRecurrentGrid,
    recurrent_grid,
)
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
    VisibilityContract,
)
from mindie_agent.sim.prediction.runtime.tile_solver import (
    LiveBufferSpec,
    TileCandidate,
    TilePipelineSpec,
    TileShape,
    solve,
)
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import (
    ModelingError,
    UnmodeledCapabilityError,
    align_up,
    dtype_bytes,
)
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, SourceRef
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.scenario_contracts import PhysicalFeasibilityVerdict

# Arch35 VectorCompute (chunk_gated_delta_rule_vector_compute.h & stage{1,2}_vf.h)
# Exact 64-FP32-lane SIMD issue counts per AIV per full 64-token chunk (2 AIVs/head):
#   [2a] CumSumExpExactVF (6 Hillis-Steele rounds + Gather/Cast) = 45 issues
#   [2b] PrepareStage1FullDimSliceVF (32 rows * (5 scalar/exp + 2*25 vec/cast/pack)) = 1760 issues
#   [3a] BuildLowerAndMaskedQktExactSliceVF (32 rows * 19 ops incl. Exp) = 608 issues
#   [3b] InverseAIVPanel8DirectBrcVFImpl (496 Brc+MulAddDst + 32*(Dup+Load+Sub+Store+Cast+Pack+Store)) = 1216 issues
#   [6c] Cast R32->R16 (4096/64) = 64 issues
#   [9a/9b] Cast delta + UpdateFp32StateByExpVF + RowMajorFp32ToCompactZnBf16VF (128*9) = 1152 issues
ARCH35_VF_LANES = 64
ARCH35_VF_GATE_ISSUES_PER_AIV = 1805
ARCH35_VF_INV_ISSUES_PER_AIV = 1824
ARCH35_VF_CAST_ISSUES_PER_AIV = 64
ARCH35_VF_STATE_ISSUES_PER_AIV = 1152
GDN_CHUNK64_TOKENS: Final = 64
GDN_CHUNK32_TOKENS: Final = 32
GDN_HEAD_DIM_K: Final = 128
GDN_CHUNK32_HEAD_DIM_V: Final = 128
GDN_CHUNK64_VALUE_DIMS: Final = frozenset({128, 256})
GDN_CHUNK64_GQA_RATIOS: Final = frozenset({1, 2, 3, 4})
GDN_CHUNK_ACTIVATION_DTYPE: Final = "bf16"
DIAG_BLOCK_WIDTH: Final = GDN_CHUNK32_TOKENS
DEFAULT_KEY_TILE: Final = 64
DEFAULT_VALUE_TILE: Final = 128
MASK_OPS_PER_PAIR: Final = 4
SYNC_SCRATCH_BYTES: Final = 32
RECOVER_SSM_FAMILIES: Final = ("kda", "gdn", "deltanet", "gla", "lightning", "retnet", "mamba")
CANN_GDN_ABI: Final = cann_symbols.ChunkGatedDeltaRule
CHUNK_GDN_FWD_ABI: Final = cann_symbols.ChunkGatedDeltaRuleFwd
RECURRENT_GDN_ABI: Final = cann_symbols.RecurrentGatedDeltaRule
FLA_GDN_ABI: Final = cann_symbols.RecurrentGatedDeltaRuleV2
NATIVE_CHUNK_GDN_ABIS: Final = frozenset({
    CANN_GDN_ABI, cann_symbols.ChunkGatedDeltaRuleArch22,
    cann_symbols.ChunkGatedDeltaRuleArch35, CHUNK_GDN_FWD_ABI,
})
NATIVE_GDN_ABIS: Final = NATIVE_CHUNK_GDN_ABIS | {RECURRENT_GDN_ABI}
_FP32_STATE_DTYPES: Final = frozenset({"fp32", "float32"})
ARCH35_GDN_AIVS_PER_HEAD = 2
GDN_REF_HEAD_DIM = 128
GDN_REF_DIM_SUM = float(GDN_REF_HEAD_DIM * 2)

CHUNK32_KERNELS = (
    "gdn_prepare_arch35_chunk32", "gdn_state_arch35_chunk32", "gdn_output_arch35_chunk32",
)
CHUNK32_ABIS = frozenset({
    "gdn_chunk32", *CHUNK32_KERNELS, "gdn_chunk32_prepare", "gdn_chunk32_state", "gdn_chunk32_output",
})
PCP_GDN_HUPDATE_RECIPE = "pcp_gdn_hupdate"
PCP_GDN_HUPDATE_ABIS = frozenset({
    PCP_GDN_HUPDATE_RECIPE,
    "chunk_gated_delta_rule_fwd_hupdate",
    "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64",
})
OPERATIONS = frozenset({
    "gdn_prefill", "gdn_chunk32", PCP_GDN_HUPDATE_RECIPE, "kda_prefill", "gdn_recurrent", "kda_recurrent",
    "causal_conv1d", "recover_ssm_verify", "recover_ssm_commit",
})
REPLAY_OPS_PER_STATE_ELEMENT = 4
REVERSE_FMA_OPS_PER_STATE_ELEMENT = 2
STATE_LIVE_COPY_COUNTS = (1, 2)
QK_INPUT_COUNT = 2


def ceil_div(value: int, width: int) -> int:
    return (value + width - 1) // width

def _positive(*values: int) -> None:
    if any(type(value) is not int or value < 1 for value in values):
        raise ModelingError("linear_attention_requires_positive_integer_geometry")

def _lengths(lengths: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(lengths, (list, tuple)) or not lengths:
        raise ModelingError("linear_attention_requires_sequence_lengths")
    _positive(*lengths)
    return tuple(lengths)

def element_bytes(dtype: str) -> int:
    width = dtype_bytes(dtype)
    if not width.is_integer():
        raise ModelingError(f"linear_attention_requires_byte_addressable_dtype:{dtype}")
    return int(width)

def _validate_flags(*flags: bool) -> None:
    if any(type(flag) is not bool for flag in flags):
        raise ModelingError("linear_attention_requires_boolean_flags")

@dataclass(frozen=True, slots=True)
class LinearAttentionContract:
    operation: str
    lengths: tuple[int, ...]
    hq: int
    hk: int
    hv: int
    dk: int
    dv: int
    bt: int = GDN_CHUNK64_TOKENS
    bv: int = DEFAULT_VALUE_TILE
    bk: int = DEFAULT_KEY_TILE
    dtype: str = "bf16"
    state_dtype: str = "fp32"
    stored_chunk_state_dtype: str = "bf16"
    gate_dtype: str = "fp32"
    beta_dtype: str = "bf16"
    use_initial_state: bool = True
    output_final_state: bool = True
    save_intermediate_state: bool = False
    save_matrices: bool = False
    abi: str = ""
    kda_template_request: str = "auto"
    l2_capacity_bytes: int | None = None
    active_l2_streams: int = 1
    chunk32: bool = False
    state_blocks: Slot[int] = EMPTY_SLOT
    state_capacity: Slot[int] = EMPTY_SLOT
    allow_empty: bool = False

    def __post_init__(self) -> None:
        if self.lengths or not self.allow_empty:
            _lengths(self.lengths)
        _positive(self.hq, self.hk, self.hv, self.dk, self.dv, self.bt, self.bv, self.bk,
                  self.active_l2_streams)
        pinned = self.abi in CHUNK32_ABIS or self.chunk32
        if pinned and (self.hv % self.hk or self.hv // self.hk not in GDN_CHUNK64_GQA_RATIOS):
            raise ModelingError("gdn_chunk32_unsupported_value_to_key_head_ratio")
        if self.hv % self.hk or self.hq % self.hk:
            raise ModelingError("linear_attention_head_groups_not_divisible")
        if self.operation not in OPERATIONS - {"causal_conv1d", PCP_GDN_HUPDATE_RECIPE}:
            raise ModelingError(f"linear_attention_operation_unsupported:{self.operation}")
        if self.bt == DIAG_BLOCK_WIDTH and not pinned:
            raise ModelingError("linear_attention_chunk32_requires_pinned_abi")
        if (self.bt not in (GDN_CHUNK64_TOKENS, DIAG_BLOCK_WIDTH)
                or pinned and (self.bt != DIAG_BLOCK_WIDTH
                               or self.operation not in {"gdn_chunk32", "gdn_prefill"})
                or self.operation == "gdn_chunk32" and not pinned):
            raise ModelingError("linear_attention_chunk_size_unsupported")
        if self.kda_template_request not in {"auto", "staged", "persistent"}:
            raise ModelingError("flash_kda_template_unsupported")
        capacity = self.l2_capacity_bytes
        if capacity is not None and (type(capacity) is not int or capacity < 0):
            raise ModelingError("linear_attention_invalid_l2_capacity")
        for dtype in (self.dtype, self.state_dtype, self.stored_chunk_state_dtype,
                      self.gate_dtype, self.beta_dtype):
            element_bytes(dtype)
        _validate_flags(self.use_initial_state, self.output_final_state,
                        self.save_intermediate_state, self.save_matrices)

def missing(code: str, message: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(capability="linear_attention", entry="linear_attention.build",
                                    code=code, message=message)

def project_native_gdn_ports(
    contract: LinearAttentionContract,
    *,
    abi_id: str,
) -> tuple[str, tuple[OperandPortSig, ...], tuple[OperandPortSig, ...]]:
    """Project canonical ordered native GDN ``OperandPortSig`` inputs/outputs for ABI verification."""
    if not isinstance(contract, LinearAttentionContract):
        raise ModelingError(f"linear_attention_contract_required:{type(contract).__name__}")
    dtype = contract.dtype.strip().lower()
    beta_dtype = contract.beta_dtype.strip().lower()
    state_dtype = contract.state_dtype.strip().lower()
    tokens = max(1, sum(contract.lengths))
    seqs = max(1, len(contract.lengths))
    operands: tuple[OperandPortSig, ...]
    if abi_id in NATIVE_CHUNK_GDN_ABIS:
        operands = (
            OperandPortSig.create("query", dtype, "ND", False, (tokens, contract.hk, contract.dk), "dense", (), "none", ()),
            OperandPortSig.create("key", dtype, "ND", False, (tokens, contract.hk, contract.dk), "dense", (), "none", ()),
            OperandPortSig.create("value", dtype, "ND", False, (tokens, contract.hv, contract.dv), "dense", (), "none", ()),
            OperandPortSig.create("beta", beta_dtype, "ND", False, (tokens, contract.hv), "dense", (), "none", ()),
            OperandPortSig.create("initial_state", state_dtype, "ND", False, (seqs, contract.hv, contract.dv, contract.dk), "dense", (), "none", ()),
            OperandPortSig.create("actual_seq_lengths", "int32", "ND", False, (seqs,), "none", (), "none", ()),
        )
        outputs = (
            OperandPortSig.create("out", dtype, "ND", False, (tokens, contract.hv, contract.dv), "dense", (), "none", ()),
            OperandPortSig.create("final_state", state_dtype, "ND", False, (seqs, contract.hv, contract.dv, contract.dk), "dense", (), "none", ()),
        )
        return "chunk_gdn", operands, outputs
    if abi_id == RECURRENT_GDN_ABI:
        state_blocks = contract.state_blocks.value_or(contract.state_capacity.value_or(tokens))
        if state_blocks < tokens:
            raise missing(
                "linear_attention_gdn_state_blocks_insufficient",
                f"{abi_id} requires state BlockNum >= T (got BlockNum={state_blocks}, T={tokens})",
            )
        operands = (
            OperandPortSig.create("query", dtype, "ND", False, (tokens, contract.hk, contract.dk), "dense", (), "none", ()),
            OperandPortSig.create("key", dtype, "ND", False, (tokens, contract.hk, contract.dk), "dense", (), "none", ()),
            OperandPortSig.create("value", dtype, "ND", False, (tokens, contract.hv, contract.dv), "dense", (), "none", ()),
            OperandPortSig.create("beta", beta_dtype, "ND", False, (tokens, contract.hv), "dense", (), "none", ()),
            OperandPortSig.create("state", state_dtype, "ND", False, (state_blocks, contract.hv, contract.dv, contract.dk), "dense", (), "none", ()),
            OperandPortSig.create("actual_seq_lengths", "int32", "ND", False, (seqs,), "none", (), "none", ()),
            OperandPortSig.create("ssm_state_indices", "int32", "ND", False, (tokens,), "none", (), "none", ()),
        )
        outputs = (
            OperandPortSig.create("out", dtype, "ND", False, (tokens, contract.hv, contract.dv), "dense", (), "none", ()),
            OperandPortSig.create("state", state_dtype, "ND", False, (state_blocks, contract.hv, contract.dv, contract.dk), "dense", (), "none", ()),
        )
        return "recurrent_gdn", operands, outputs
    raise ModelingError(f"linear_attention_native_gdn_abi_unsupported:{abi_id}")

@dataclass(frozen=True, slots=True)
class StateResidencyReport:
    total_chunks: int
    state_tile_bytes: int
    live_copies: int
    owner_ub_bytes: int
    chunk_bank_bytes: int
    l2_hit_bytes: int
    dram_miss_bytes: int
    evicted_chunks: int
    compulsory_store_bytes: int
    reload_bytes: int
    persistent_ub_resident: bool
    l1_state_ring_bytes: int = 0

    @property
    def staged_chunk_bank_bytes(self) -> int:
        return self.chunk_bank_bytes

def analyze_state_residency(
    contract: LinearAttentionContract, datapath: DatapathCapabilitySpec,
    *, persistent: bool = False, live_copies: int = 1,
    qkv_gate_correction_scratch: int | None = None, sync_scratch: int = SYNC_SCRATCH_BYTES,
    l1_state_ring_bytes: int = 0,
) -> StateResidencyReport:
    path = datapath
    if live_copies not in STATE_LIVE_COPY_COUNTS or type(live_copies) is not int:
        raise ModelingError("linear_attention_invalid_state_copies")
    tile = FP32_BYTES * contract.bv * contract.bk
    scratch = qkv_gate_correction_scratch
    if scratch is None:
        gate_width = contract.bk if contract.operation.startswith("kda_") else 1
        # Ascend AIV decode recurrences upcast BF16/FP16 Q/K/V/gate/beta inputs
        # into FP32 (4B/elem) UB working vectors; chunked prefill Q/K/V stay
        # in Cube L1 so only recurrent ops budget 4B/elem UB scratch here.
        is_recurrent = contract.operation.endswith("_recurrent")
        qkv_elem = max(FP32_BYTES, element_bytes(contract.dtype)) if is_recurrent else element_bytes(contract.dtype)
        gate_elem = max(FP32_BYTES, element_bytes(contract.gate_dtype)) if is_recurrent else element_bytes(contract.gate_dtype)
        beta_elem = max(FP32_BYTES, element_bytes(contract.beta_dtype)) if is_recurrent else element_bytes(contract.beta_dtype)
        scratch_tokens = min(max(contract.lengths, default=1), contract.bt) if is_recurrent else contract.bt
        scratch = scratch_tokens * (
            (QK_INPUT_COUNT * contract.bk + contract.bv) * qkv_elem
            + gate_width * gate_elem + beta_elem
            + FP32_BYTES * contract.bv
        )
    chunks = sum(ceil_div(length, contract.bt) for length in contract.lengths)
    buffers: tuple[LiveBufferSpec, ...] = (
        LiveBufferSpec("fp32_state", "ub", tile, 0, 1, owner_kind="aiv", slots=live_copies),
        LiveBufferSpec("operands_and_correction", "ub", scratch, 0, 1, owner_kind="aiv"),
        LiveBufferSpec("sync", "ub", sync_scratch, 0, 1, owner_kind="aiv"),
    )
    capacities = {"ub": path.usable_bytes("ub")}
    if l1_state_ring_bytes:
        buffers += (LiveBufferSpec("state_ring", "l1", l1_state_ring_bytes, 0, 1, owner_kind="aic"),)
        capacities["l1"] = path.usable_bytes("l1")
    candidate = TileCandidate(
        "chunk_recurrence", TileShape(contract.bt, contract.bv, contract.bk), live_copies,
        (path.aic_count, path.aiv_count), len(contract.lengths) * contract.hv, 1,
        buffers, owner_axis="aiv",
    )
    hw = SimpleNamespace(buffers=capacities, datapath=path, stream_owners=None)
    solve(TilePipelineSpec("linear_attention", (candidate,)), EMPTY_SLOT, hw)
    ub = live_copies * tile + scratch + sync_scratch
    if persistent or contract.operation not in {"gdn_prefill", "gdn_chunk32", "kda_prefill"}:
        return StateResidencyReport(chunks, tile, live_copies, ub, 0, 0, 0, 0, 0, 0,
                                    persistent, l1_state_ring_bytes)

    head_bytes = contract.dv * contract.dk * element_bytes(contract.stored_chunk_state_dtype)
    chunk_bytes = contract.hv * head_bytes
    size = chunks * chunk_bytes
    capacity = (path.usable_bytes("l2") if contract.l2_capacity_bytes is None else contract.l2_capacity_bytes)
    die = 0
    allocation = "chunk_state_bank"
    view = AdmissionMemoryView({die: capacity})
    for stream in range(contract.active_l2_streams):
        view.enter_stream(die, str(stream))
    key = ReuseKey(die, allocation, 0, "0")
    runs = AddressRunPlan((AddressRun(0, chunks * contract.hv, head_bytes, head_bytes),))
    read = MemoryAccessPattern(allocation, 0, die, 0, "read", "mte2_aic", size, runs, Slot.of(key))
    write = replace(read, direction="write", pipe="mte3",
                    visibility=VisibilityContract(live_out=True))
    aligned = runs.aligned_copy_bytes()
    _, stores = view.admit_access(write, Slot.of(aligned))
    hits, misses = view.preview_access(read, Slot.of(aligned))
    return StateResidencyReport(chunks, tile, live_copies, ub, size, hits, misses,
                                min(chunks, ceil_div(misses, chunk_bytes)), stores, misses, False)

@dataclass(frozen=True, slots=True)
class RankOneTransition:
    family: str
    state_axes: tuple[str, str]
    decay_kind: str
    correction_field_bytes: int
    key_field_bytes: int
    decay_field_bytes: int
    extra_field_bytes: int
    reconstruction_rule: str
    rounding_points: tuple[str, ...]
    record_dtype: str
    state_dtype: str
    kg_dtype: str
    upstream_verified: bool

    @property
    def record_bytes(self) -> int:
        return self.correction_field_bytes + self.key_field_bytes + self.decay_field_bytes + self.extra_field_bytes

def rank_one_transition(family: str, dk: int, dv: int, *, state_dtype: str = "fp32",
                        kg_dtype: str = "bf16", gated: bool = False,
                        factors: Mapping[str, tuple[int, ...]] | None = None) -> RankOneTransition:
    _positive(dk, dv)
    element_bytes(state_dtype)
    packed = element_bytes(kg_dtype)
    _validate_flags(gated)
    if family not in RECOVER_SSM_FAMILIES:
        raise ModelingError(f"recover_ssm_family_unsupported:{family}")
    if factors is not None and (
        family != "mamba" or dict(factors) != {"B": (dk,), "dt": (), "A_diag": (dk,), "C_proj": (dk,)}
    ):
        raise ModelingError("recover_ssm_mamba_requires_selective_rank_one_factors")
    decay_kind, rule = {
        "kda": ("keywise", "exp(gate) * S + correction outer raw_K"),
        "gdn": ("scalar", "decay * S + correction outer normalized_K"),
        "deltanet": ("scalar" if gated else "identity", "decay * S + correction outer K"),
        "gla": ("separable", "g_v[:, None] * S * g_k[None, :] + correction outer K"),
        "lightning": ("head", "head_decay * S + V outer K"),
        "retnet": ("head", "retention_decay * S + projected_V outer projected_K"),
        "mamba": ("diagonal_selective", "exp(dt * A_diag) * S + dt * input outer B; read with C_proj"),
    }[family]
    key, decay, extra = FP32_BYTES * dk, FP32_BYTES, 0
    if family in {"kda", "gla"}:
        key = decay = dk * packed
        if family == "gla":
            extra = dv * packed  # Value-axis decay remains live with a zero correction.
    elif family == "deltanet" and not gated:
        decay = 0
    elif family == "mamba" and gated:
        key, decay, extra = dk * packed, packed, dk * packed
    mixed = family in {"kda", "gla"} or family == "mamba" and gated
    return RankOneTransition(
        family, ("value", "key"), decay_kind, FP32_BYTES * dv, key, decay, extra, rule,
        ("record_store", "checkpoint_publish") if mixed else ("checkpoint_publish",),
        f"fp32+{kg_dtype}" if mixed else "fp32", state_dtype, kg_dtype, family in {"gdn", "kda"},
    )

@dataclass(frozen=True, slots=True)
class RecoverSsmVerifyPlan:
    transition: RankOneTransition
    q: int
    state_read_bytes: int
    record_write_bytes: int
    output_tokens: int
    single_checkpoint: bool

@dataclass(frozen=True, slots=True)
class RecoverSsmCommitPlan:
    transition: RankOneTransition
    q: int
    a: int
    state_read_bytes: int
    record_read_bytes: int
    vector_ops: int
    state_write_bytes: int
    base_version: int
    published_version: int
    skipped_zero_accept: bool
    boundary_checkpoints: tuple[int, ...] = ()

def build_recover_ssm_verify(family: str, dk: int, dv: int, *, q: int, heads: int = 1,
                             sequences: int = 1, state_dtype: str = "fp32",
                             kg_dtype: str = "bf16", gated: bool = False,
                             factors: Mapping[str, tuple[int, ...]] | None = None) -> RecoverSsmVerifyPlan:
    _positive(q, heads, sequences)
    transition = rank_one_transition(family, dk, dv, state_dtype=state_dtype,
                                     kg_dtype=kg_dtype, gated=gated, factors=factors)
    owners = heads * sequences
    return RecoverSsmVerifyPlan(transition, q, owners * dk * dv * element_bytes(state_dtype),
                               owners * q * transition.record_bytes if q > 1 else 0, q * sequences, q == 1)

def build_recover_ssm_commit(family: str, dk: int, dv: int, *, q: int, a: int, heads: int = 1,
                             sequences: int = 1, state_dtype: str = "fp32", kg_dtype: str = "bf16",
                             gated: bool = False, base_version: int = 0,
                             boundary_checkpoints: tuple[int, ...] = (),
                             factors: Mapping[str, tuple[int, ...]] | None = None) -> RecoverSsmCommitPlan:
    _positive(q, heads, sequences)
    if type(a) is not int or not 0 <= a <= q:
        raise ModelingError("recover_ssm_requires_integer_acceptance")
    if type(base_version) is not int or base_version < 0:
        raise ModelingError("recover_ssm_base_version_invalid")
    boundaries = tuple(boundary_checkpoints)
    if any(type(point) is not int or not 1 <= point <= q for point in boundaries) or (
        tuple(sorted(set(boundaries))) != boundaries
    ):
        raise ModelingError("recover_ssm_boundary_checkpoints_invalid")
    verify = build_recover_ssm_verify(family, dk, dv, q=q, heads=heads, sequences=sequences,
                                     state_dtype=state_dtype, kg_dtype=kg_dtype, gated=gated, factors=factors)
    state = verify.state_read_bytes if a else 0
    checkpoints = tuple(point for point in boundaries if point <= a)
    replay_tokens = a * heads * sequences if q > 1 else 0
    if family in {"gdn", "kda"}:
        vec_ops = (
            REVERSE_FMA_OPS_PER_STATE_ELEMENT * (a + 1) * heads * sequences * dk * dv
            if (q > 1 and a > 0) else 0
        )
    else:
        vec_ops = (REPLAY_OPS_PER_STATE_ELEMENT + (family == "gla")) * replay_tokens * dk * dv
    return RecoverSsmCommitPlan(
        verify.transition, q, a, state, replay_tokens * verify.transition.record_bytes,
        vec_ops,
        state * (1 + sum(point < a for point in checkpoints)),
        base_version, base_version + int(a > 0), a == 0, checkpoints,
    )


def can_run_gdn_chunk64(
    local_hk: int,
    local_hv: int,
    k_dim: int,
    v_dim: int,
    *,
    activation_dtype: str = GDN_CHUNK_ACTIVATION_DTYPE,
    state_dtype: str = "fp32",
    composite_v128_only: bool = False,
) -> bool:
    """True when local head geometry satisfies the Arch35 ``Chunk64`` tiling domain."""
    if local_hk <= 0 or local_hv <= 0 or local_hv % local_hk != 0:
        return False
    if (local_hv // local_hk) not in GDN_CHUNK64_GQA_RATIOS:
        return False
    if int(k_dim) != GDN_HEAD_DIM_K:
        return False
    if composite_v128_only:
        if int(v_dim) != GDN_CHUNK32_HEAD_DIM_V:
            return False
    elif int(v_dim) not in GDN_CHUNK64_VALUE_DIMS:
        return False
    return activation_dtype == GDN_CHUNK_ACTIVATION_DTYPE and state_dtype == "fp32"


def can_run_gdn_chunk32(
    local_hk: int,
    local_hv: int,
    k_dim: int,
    v_dim: int,
    *,
    activation_dtype: str = GDN_CHUNK_ACTIVATION_DTYPE,
    state_dtype: str = "fp32",
) -> bool:
    """True when local head geometry satisfies the Arch35 ``Chunk32`` (PR #22147) domain."""
    if local_hk <= 0 or local_hv <= 0 or local_hv % local_hk != 0:
        return False
    if (local_hv // local_hk) not in GDN_CHUNK64_GQA_RATIOS:
        return False
    if int(k_dim) != GDN_HEAD_DIM_K or int(v_dim) != GDN_CHUNK32_HEAD_DIM_V:
        return False
    return activation_dtype == GDN_CHUNK_ACTIVATION_DTYPE and state_dtype == "fp32"


def local_gdn_geometry(plan: LayerPlan, tp: int) -> tuple[int, int, int, int]:
    """Return ``(local_hk, local_hv, dk, dv)`` for one GDN ``LayerPlan`` at ``tp``."""
    degree = max(1, int(tp))
    raw_hk = int(plan.linear_key_heads or plan.linear_heads)
    raw_hv = int(plan.linear_value_heads or plan.linear_heads)
    dk = int(plan.linear_key_head_dim or plan.linear_head_dim)
    dv = int(plan.linear_head_dim)
    return math.ceil(raw_hk / degree), math.ceil(raw_hv / degree), dk, dv


def model_supports_gdn_chunk64(model: ModelSpec, tp: int) -> bool:
    """True when every GDN layer of ``model`` fits the native ``Chunk64`` composite."""
    gdn_plans = [p for p in model.layer_plans if p.attention == "gdn"]
    if not gdn_plans:
        return False
    act = model.activation_dtype
    for plan in gdn_plans:
        if plan.conv_state_dtype != act:
            return False
        hk, hv, dk, dv = local_gdn_geometry(plan, tp)
        state_dt = plan.recurrent_state_dtype
        if not can_run_gdn_chunk64(
            hk, hv, dk, dv,
            activation_dtype=act, state_dtype=state_dt, composite_v128_only=True,
        ):
            return False
    return True


def model_supports_gdn_chunk32(model: ModelSpec, tp: int) -> bool:
    """True when every GDN layer of ``model`` fits the native ``Chunk32`` composite."""
    gdn_plans = [p for p in model.layer_plans if p.attention == "gdn"]
    if not gdn_plans:
        return False
    act = model.activation_dtype
    for plan in gdn_plans:
        if plan.conv_state_dtype != act:
            return False
        hk, hv, dk, dv = local_gdn_geometry(plan, tp)
        state_dt = plan.recurrent_state_dtype
        if not can_run_gdn_chunk32(
            hk, hv, dk, dv, activation_dtype=act, state_dtype=state_dt,
        ):
            return False
    return True

@dataclass(frozen=True, slots=True)
class WyChunkWork:
    kkt_flops: int
    qkt_flops: int
    offdiag_inv_flops: int
    kcd_flops: int
    u_flops: int
    r_flops: int
    o_inter_flops: int
    delta_flops: int
    o_intra_flops: int
    gate_ops: int
    mask_ops: int
    diag_inv_ops: int
    cast_ops: int
    state_update_ops: int

    @property
    def vector_ops(self) -> int:
        return self.gate_ops + self.mask_ops + self.diag_inv_ops + self.cast_ops + self.state_update_ops


def compute_wy_chunk_work(c: int, dk: int, dv: int, bt: int = GDN_CHUNK64_TOKENS) -> WyChunkWork:
    if any(type(value) is not int or value < 1 for value in (c, dk, dv, bt)):
        raise ModelingError("linear_attention_requires_positive_integer_geometry")
    if c > bt or bt not in (DIAG_BLOCK_WIDTH, GDN_CHUNK64_TOKENS):
        raise ModelingError("linear_attention_invalid_wy_chunk")
    blocks = (min(c, DIAG_BLOCK_WIDTH), max(0, c - DIAG_BLOCK_WIDTH))
    diagonal = sum(2 * sum(row * (row - 1) // 2 for row in range(width)) for width in blocks)
    strict_lower = c * (c - 1) // 2
    # cumsum, expG, beta/exp and Q scale/exp products, Kg exponent then scale.
    gates = c - 1 + c + 2 * c + (2 * c * dk + c * dv + c * (2 + dk))
    masks = MASK_OPS_PER_PAIR * (2 * strict_lower + c)
    score = 2 * c * c * dk
    value = 2 * c * c * dv
    cross = 2 * c * dk * dv
    inverse = 2 * (2 * DIAG_BLOCK_WIDTH * DIAG_BLOCK_WIDTH**2) if c > DIAG_BLOCK_WIDTH else 0
    return WyChunkWork(score, score, inverse, score, value, cross, cross, cross, value,
                       gates, masks, diagonal, c * dv, 2 * dk * dv)


def check_linear_attn_physical_feasibility(
    *,
    chunk_size: int,
    wy_transform_flops: int,
    state_dtype: str,
    required_ub_bytes: int,
    available_ub_bytes: int,
    is_recover_ssm: bool = False,
    rollback_depth: int = 0,
) -> PhysicalFeasibilityVerdict:
    """Check pure hardware-physics feasibility for linear attention and RecoverSSM.

    Enforces non-zero WY ``q(q-1)/2`` transform work for ``chunk_size > 1``,
    FP32 recurrent state precision, fail-closed UB residency (zero clamping),
    and positive ``rollback_depth`` when ``is_recover_ssm`` is active.
    """
    if isinstance(required_ub_bytes, bool) or not isinstance(required_ub_bytes, int) or required_ub_bytes < 0:
        raise ModelingError(f"linear_attn_required_ub_invalid:{required_ub_bytes!r}")
    if isinstance(available_ub_bytes, bool) or not isinstance(available_ub_bytes, int) or available_ub_bytes < 0:
        raise ModelingError(f"linear_attn_available_ub_invalid:{available_ub_bytes!r}")

    req_ub = required_ub_bytes
    avail_ub = available_ub_bytes

    def _reject(reason: str, detail: str) -> PhysicalFeasibilityVerdict:
        return PhysicalFeasibilityVerdict(
            feasible=False,
            reason_code=reason,
            detail=detail,
            required_sram_bytes=req_ub,
            available_sram_bytes=avail_ub,
        )

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        return _reject("linear_attention_invalid_wy_chunk", f"chunk_size={chunk_size!r}")

    strict_pairs = chunk_size * (chunk_size - 1) // 2 if chunk_size > 1 else 0
    if isinstance(wy_transform_flops, bool) or not isinstance(wy_transform_flops, int) or wy_transform_flops < 0:
        return _reject(
            "linear_attn_wy_transform_omitted",
            f"chunk_size={chunk_size}:wy_transform_flops={wy_transform_flops!r}",
        )
    if chunk_size > 1 and (strict_pairs <= 0 or wy_transform_flops <= 0):
        return _reject(
            "linear_attn_wy_transform_omitted",
            f"chunk_size={chunk_size}:strict_lower_pairs={strict_pairs}:wy_transform_flops={wy_transform_flops}",
        )

    norm_state = str(state_dtype or "").strip().lower()
    if norm_state not in _FP32_STATE_DTYPES:
        return _reject(
            "linear_attn_state_precision_mismatch",
            f"state_dtype={norm_state}:required=fp32",
        )

    if req_ub > avail_ub:
        return _reject(
            "linear_attn_state_ub_overflow",
            f"required_ub_bytes={req_ub}>available_ub_bytes={avail_ub}",
        )

    eff_depth = 0
    if is_recover_ssm:
        if isinstance(rollback_depth, bool) or not isinstance(rollback_depth, int) or rollback_depth <= 0:
            return _reject(
                "recover_ssm_rollback_depth_invalid",
                f"rollback_depth={rollback_depth!r}:required>=1",
            )
        eff_depth = rollback_depth

    return PhysicalFeasibilityVerdict(
        feasible=True,
        reason_code="linear_attn_wy_and_state_verified",
        detail=(
            f"chunk_size={chunk_size}:pairs={strict_pairs}:wy_flops={wy_transform_flops}"
            f":ub={req_ub}/{avail_ub}:rollback_depth={eff_depth}"
        ),
        required_sram_bytes=req_ub,
        available_sram_bytes=avail_ub,
    )


def arch35_gdn_vf_vector_ops(rows: int, dk: int, dv: int) -> tuple[int, int, int, int]:
    """Return exact (gate, mask_inv, cast_r, state_upd) 64-lane VF ops per head-chunk."""
    row_scale = rows / float(GDN_CHUNK64_TOKENS)
    dim_scale = (dk * dv) / float(GDN_REF_HEAD_DIM * GDN_REF_HEAD_DIM)
    scale_2a2b = row_scale * (dk + dv) / GDN_REF_DIM_SUM
    # BuildLowerAndMaskedQktExactSliceVF + InverseAIVPanel8DirectBrcVFImpl execute fixed 64x64 VF panels.
    scale_3a3b = 1.0
    gate_ops = int(round(ARCH35_GDN_AIVS_PER_HEAD * ARCH35_VF_GATE_ISSUES_PER_AIV * ARCH35_VF_LANES * scale_2a2b))
    inv_ops = int(round(ARCH35_GDN_AIVS_PER_HEAD * ARCH35_VF_INV_ISSUES_PER_AIV * ARCH35_VF_LANES * scale_3a3b))
    cast_ops = int(round(ARCH35_GDN_AIVS_PER_HEAD * ARCH35_VF_CAST_ISSUES_PER_AIV * ARCH35_VF_LANES * scale_2a2b))
    state_ops = int(round(ARCH35_GDN_AIVS_PER_HEAD * ARCH35_VF_STATE_ISSUES_PER_AIV * ARCH35_VF_LANES * dim_scale))
    return gate_ops, inv_ops, cast_ops, state_ops


def recurrent_cube_caps(
    work: ResourceWorkTerms, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[PipeCapTerm, ...]:
    """Bind the MTE1 and Fixpipe ceilings for aggregate recurrent cube stages."""
    caps = []
    if work.mte1_bytes:
        rate = arch.chip_pipe_rate("mte1")
        for metric in ("l1_to_l0a_bytes_per_s_per_aic", "l1_to_l0b_bytes_per_s_per_aic"):
            measured_band = hw.primitive_band("P02_load_data", metric)
            measured = measured_band.value if measured_band.found else None
            if measured is not None:
                cap = PipeCapTerm("mte1", measured, rate_scope="per_aic")
                rate = min(rate, cap.resolved_chip_rate(arch))
        caps.append(PipeCapTerm("mte1", rate / 1000, rate_scope="chip_total"))
    if work.fixpipe_bytes:
        rate = arch.chip_pipe_rate("fixpipe")
        measured_band = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
        measured = measured_band.value if measured_band.found else None
        if measured is not None:
            cap = PipeCapTerm("fixpipe", measured, rate_scope="per_aic")
            rate = min(rate, cap.resolved_chip_rate(arch))
        caps.append(PipeCapTerm("fixpipe", rate / 1000, rate_scope="chip_total"))
    return tuple(caps)


def recurrent_pipe_time_us(work: ResourceWorkTerms, arch: DieMicroarchSpec) -> float:
    return max(
        (amount * 1e6 / arch.chip_pipe_rate(pipe) for pipe, amount in (
            ("mte1", work.mte1_bytes),
            ("fixpipe", work.fixpipe_bytes),
            ("mte2_aic", work.mte2_aic_bytes),
            ("mte2_aiv", work.mte2_aiv_bytes),
            ("mte3", work.mte3_bytes),
        ) if amount),
        default=0.0,
    )


_STATE_TILE_ELEMENTS = 8192
_VALUE_TILE_COLUMN_LIMIT = 256


def head_ownership(
    lengths: Sequence[int], heads: int, blocks: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Source IsCurrentBlock accumulates whole-head lengths before advancing."""
    target = max(math.ceil(sum(lengths) * heads / blocks), max(lengths))
    owners: list[list[tuple[int, int]]] = [[] for _ in range(blocks)]
    owner, load = 0, 0
    for seq, q in enumerate(lengths):
        if q == 0:
            continue
        remaining = heads
        while remaining:
            count = min(remaining, math.ceil((target - load) / q))
            owners[owner].append((seq, count))
            remaining -= count
            load += count * q
            if load >= target:
                owner += 1
                load = 0
    return tuple(tuple(segments) for segments in owners if segments)


def state_value_step(aligned_key: int) -> int:
    columns = _STATE_TILE_ELEMENTS // aligned_key
    if columns > _VALUE_TILE_COLUMN_LIMIT:
        columns = _VALUE_TILE_COLUMN_LIMIT - 1
    return columns // VECTOR_LANE_ALIGNMENT * VECTOR_LANE_ALIGNMENT


# Caller citations used when projecting source evidence.
_RECOVER_SSM_VERIFY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py",
    "074c8ff4ab0453a25ae3356aa941b6cfe5a67b522161d2ed590174d64d3213bc",
)
_RECOVER_SSM_COMMIT = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/triton/gdn/gdn_recoverssm_commit.py",
    "2415290516c4dd8bbea10e209d45f0bc8cc3b2b3ca8472ad13bce6370aa14c74",
)
_CALLER_OPS_GDN_CHECKPOINT_PY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/gdn_checkpoint.py",
    "9cfddad754158cc60e99949748aa9ec72b061692d7628c47c37ca62d2194a9d6",
)

_CUBE_TILE = 16
_TRIANGULAR_SOLVE_DIVISOR = 3
FP32_BYTES: Final = 4
_NATIVE_DECODE_MAX_ROWS = 8
_NATIVE_DECODE_MAX_DIM = 512
_ARCH35_STATE_SLOTS = 3
_ARCH35_SCRATCH_BYTES = (2 * 32 + 5 * 16 + 2) * 1024
_ARCH22_RESERVED_BYTES = 128
_ARCH22_COLUMN_SCRATCH = 3 * FP32_BYTES
_ARCH22_INPUT_BYTES = 2 + FP32_BYTES  # BF16 inputs and FP32 compute copy
_ARCH22_GATE_BYTES = FP32_BYTES + _ARCH22_INPUT_BYTES  # gamma plus beta
_ARCH35_UPDATE_FENCES = 6
_ARCH22_UPDATE_FENCES = 8
_FLA_DOT_FENCES = 3  # arch22::DotRows multiplies, folds halves and reduces.
_GDN_PREFIX_OPERANDS = 4
_CUBE_SCORE_OPERANDS = 3
_CUBE_SCORE_LOADS = 5
_WY_MIN_ROWS = 2
_WY_MAX_ROWS = 8
_GDN_DECODE_IMPL = "ascend_gdn_decode"
_STATE_TRANSFER_ABIS = frozenset({"_gather_ssm_states_kernel", "_scatter_ssm_states_kernel"})
_FLOPS_PER_MAC: Final = 2
_PREFILL_OPS_PER_STATE_ELEMENT: Final = 4
_GDN_L2_NORM_OPS: Final = 5
_GDN_PREPARE_SCALE_OPS: Final = 6
_GDN_GATE_CUMSUM_OPS: Final = 4
_GDN_CAUSAL_DECAY_OPS: Final = 7
_GDN_CHUNK32_INVERSE_OPS: Final = 66464
_GDN_MAX_TASK_GROUP_HEADS: Final = 4
_GDN_CHUNK32_AIC_CORES: Final = 32
_GDN_OUTPUT_FUSE_OPS: Final = 5
_KDA_PRODUCT_COUNT: Final = 2
_KDA_SOLVE_BYTES_PER_PAIR: Final = 32
_KDA_WY_KEY_TENSORS: Final = 3
_KDA_WY_OPS_PER_ELEMENT: Final = 4


def _bytes(elements: int, dtype: str) -> int:
    # Each MX block has its own full scale byte, including a partial tail block.
    if dtype in {"mxfp4", "mx_fp4", "mxfp4_e2m1"}:
        return ceil(elements / 32) + ceil(elements / 2)
    if dtype in {"mxfp8", "mx_fp8", "mxfp8_e4m3"}:
        return ceil(elements / 32) + elements
    return ceil(elements * dtype_bytes(dtype))


def _matrix_dtype(
    spec: RecurrentKernelSpec, gdn: GdnParams, hw: ResolvedHardwareEnv
) -> ComputePrecision:
    if gdn.fp32_mmad_mode and DTypeCode.HF32 in hw.microarch.value.native_matrix_dtypes:
        return "hf32"
    if spec.dtype in {"fp16", "float16"}:
        return "fp16"
    # GDN cube operands use 16-bit contractions after unpacking quantized projections.
    return "bf16"


def _vector(ops: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)) if ops else ResourceWorkTerms()


def _load(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(hbm_read_bytes=size, mte2_aiv_bytes=size)


def _load_cube(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(hbm_read_bytes=size, mte2_aic_bytes=size)


def _store(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(hbm_write_bytes=size, mte3_bytes=size)


def _cube(
    dtype: ComputePrecision, flops: int, operands: int, accumulators: int
) -> ResourceWorkTerms:
    width = 4 if dtype == "hf32" else 2
    return ResourceWorkTerms(
        aic_flops=((dtype, flops),), mte1_bytes=operands * width, fixpipe_bytes=accumulators * 4
    )


def _total(runs: Iterable[tuple[LeafStageSpec, int]]) -> ResourceWorkTerms:
    cube: defaultdict[ComputePrecision, float] = defaultdict(int)
    vector: defaultdict[ComputePrecision, float] = defaultdict(int)
    extended: defaultdict[tuple[ExtendedPipeName, WorkUnit], float] = defaultdict(float)
    generic_vector = 0.0
    mte1: float = 0
    mte2_aic: float = 0
    mte2_aiv: float = 0
    mte3: float = 0
    fixpipe: float = 0
    reads: float = 0
    writes: float = 0
    for stage, repeats in runs:
        work = stage.work
        for dtype, flops in work.aic_flops:
            cube[dtype] += flops * repeats
        for dtype, ops in work.aiv_ops_by_dtype:
            vector[dtype] += ops * repeats
        if not work.aiv_ops_by_dtype:
            generic_vector += work.aiv_ops * repeats
        for term in work.extended:
            extended[(term.pipe, term.unit)] += term.amount * repeats
        mte1 += work.mte1_bytes * repeats
        mte2_aic += work.mte2_aic_bytes * repeats
        mte2_aiv += work.mte2_aiv_bytes * repeats
        mte3 += work.mte3_bytes * repeats
        fixpipe += work.fixpipe_bytes * repeats
        reads += work.hbm_read_bytes * repeats
        writes += work.hbm_write_bytes * repeats
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()),
        aiv_ops=generic_vector,
        aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=mte1,
        mte2_aic_bytes=mte2_aic,
        mte2_aiv_bytes=mte2_aiv,
        mte3_bytes=mte3,
        fixpipe_bytes=fixpipe,
        hbm_read_bytes=reads,
        hbm_write_bytes=writes,
        extended=tuple(
            PipeWorkTerm(pipe, amount, unit) for (pipe, unit), amount in extended.items() if amount
        ),
    )


def _chain(stages: tuple[LeafStageSpec, ...]) -> tuple[SyncEdge, ...]:
    return tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(stages))


def _inverse_merge_products(tiles: int) -> tuple[int, int, int, int]:
    """Count the -D⁻¹ C A⁻¹ products in each block-triangular merge level."""
    flops = operands = accumulators = levels = 0
    span = 1
    while span < tiles:
        for first in range(0, tiles - span, 2 * span):
            left = span * _CUBE_TILE
            right = min(span, tiles - first - span) * _CUBE_TILE
            flops += 2 * right * left * (left + right)
            operands += left**2 + right**2 + 2 * right * left
            accumulators += 2 * right * left
        levels += 1
        span *= 2
    return flops, operands, accumulators, levels


@dataclass(frozen=True, slots=True)
class _GdnWork:
    spec: RecurrentKernelSpec
    gdn: GdnParams
    cube_dtype: ComputePrecision
    resident_ports: frozenset[str]
    stage_through_gm: bool

    @property
    def state_bytes(self) -> int:
        return _bytes(self.gdn.dk * self.gdn.dv, self.spec.state_dtype) * self.gdn.hv

    def inputs(self, rows: int, *, grouped: bool) -> int:
        g = self.gdn
        q_heads, k_heads = (g.hq, g.hk) if grouped else (g.hv, g.hv)
        tensors = (
            ("q", g.dk * q_heads, self.spec.dtype),
            ("k", g.dk * k_heads, self.spec.dtype),
            ("v", g.dv * g.hv, self.spec.dtype),
            ("gate", g.hv, g.gate_dtype),
            ("beta", g.hv, g.beta_dtype),
        )
        return rows * sum(
            _bytes(width, dtype)
            for name, width, dtype in tensors
            if name not in self.resident_ports
        )

    def conversion_ops(self, rows: int, *, grouped: bool) -> int:
        if self.spec.dtype in {"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"}:
            return 0
        g = self.gdn
        key_heads = g.hq + g.hk if grouped else 2 * g.hv
        return rows * (key_heads * g.dk + g.hv * g.dv)

    def chunk(
        self,
        rows: int,
        initial: bool,
        publish: bool,
        *,
        count: int,
        hw: ResolvedHardwareEnv,
        fixpipe_setup_ms: float,
        paired_sync_ms: float,
    ) -> WavePhaseSpec:
        g = self.gdn
        t, k, v = (align_up(dim, _CUBE_TILE) for dim in (rows, g.dk, g.dv))
        h = g.hv * count
        # Gram matrix, block triangular inverse, then the W and U products.
        gram = _cube(self.cube_dtype, 2 * h * t * t * k, 2 * h * t * k, h * t * t)
        inverse_flops, inverse_operands, inverse_accumulators, merge_levels = (
            _inverse_merge_products(t // _CUBE_TILE)
        )
        inverse = _cube(
            self.cube_dtype,
            h * inverse_flops,
            h * inverse_operands,
            h * inverse_accumulators,
        ) if merge_levels else ResourceWorkTerms()
        prepare = _cube(
            self.cube_dtype,
            2 * h * t * t * (k + v),
            h * (2 * t * t + t * (k + v)),
            h * t * (k + v),
        )
        state = _cube(
            self.cube_dtype,
            2 * h * t * k * v * (initial + publish),
            h * ((t * k + k * v) * initial + (t * k + t * v) * publish),
            h * (t * v * initial + k * v * publish),
        )
        output = _cube(
            self.cube_dtype,
            2 * h * (t * t * (k + v) + t * k * v * initial),
            h * (2 * t * k + t * t + t * v + (t * k + k * v) * initial),
            h * (t * t + t * v * (1 + initial)),
        )
        pairs = rows * (rows - 1) // 2
        # Diagonal blocks solve locally. Off-diagonal blocks use the Cube merges.
        blocks, tail = divmod(rows, _CUBE_TILE)
        solve = sum(
            count * width * (width - 1) * (width - 2) // _TRIANGULAR_SOLVE_DIVISOR
            for count, width in ((blocks, _CUBE_TILE), (1, tail))
        )
        gate = (rows - 1) + 3 * pairs + rows * (g.dk + g.dv)
        transition = rows * g.dv * (1 + initial) + (2 * g.dk * g.dv if publish else 0)
        epilogue = 3 * pairs + rows * g.dv * (1 + initial)
        stored_chunk = _bytes(g.dk * g.dv, g.stored_chunk_state_dtype) * g.hv
        writes = _bytes(g.hv * g.dv, self.spec.dtype) * rows
        writes += stored_chunk if g.save_intermediate_state and publish else 0
        writes += _bytes(rows * rows, self.spec.dtype) * g.hv if g.save_matrices else 0
        stages = [
            LeafStageSpec("load_chunk", _load(self.inputs(rows, grouped=True) * count)),
            LeafStageSpec(
                "gate_scan", _vector(gate * h + self.conversion_ops(rows, grouped=True) * count)
            ),
            LeafStageSpec("gram_product", gram, latency_ms=fixpipe_setup_ms),
            LeafStageSpec(
                "triangular_solve", _vector((solve + 2 * pairs) * h), latency_ms=paired_sync_ms
            ),
        ]
        if merge_levels:
            stages.append(LeafStageSpec(
                "inverse_merges", inverse,
                latency_ms=merge_levels * (2 * fixpipe_setup_ms + paired_sync_ms),
            ))
        stages.append(LeafStageSpec("wy_products", prepare, latency_ms=2 * fixpipe_setup_ms))
        if self.stage_through_gm:
            # The rolling kernel crosses GM between prepare, recurrence and output.
            # W and U feed recurrence. The materialized value correction feeds output.
            width = FP32_BYTES if self.cube_dtype == "hf32" else 2
            wy_bytes = h * t * (k + v) * width
            stages.extend((
                LeafStageSpec("store_wy", _store(wy_bytes)),
                LeafStageSpec("reload_wy", _load_cube(wy_bytes)),
            ))
        stages.extend((
            LeafStageSpec("state_products", state, latency_ms=(initial + publish) * fixpipe_setup_ms),
            LeafStageSpec("state_update", _vector(transition * h)),
        ))
        if self.stage_through_gm:
            correction_bytes = h * t * v * width
            stages.extend((
                LeafStageSpec("store_value_correction", _store(correction_bytes)),
                LeafStageSpec("reload_value_correction", _load_cube(correction_bytes)),
            ))
        stages.extend((
            LeafStageSpec("output_products", output, latency_ms=(2 + initial) * fixpipe_setup_ms),
            LeafStageSpec("output_epilogue", _vector(epilogue * h)),
            LeafStageSpec("store_chunk", _store(writes * count)),
        ))
        capped_stages = tuple(replace(stage, caps=recurrent_cube_caps(stage.work, hw, hw.microarch.value))
                              for stage in stages)
        # A following chunk may load early, while its state product needs the prior update.
        edges = (*_chain(capped_stages), SyncEdge("state_update", "state_products", "loop_lag", 1))
        return WavePhaseSpec("chunk", capped_stages, edges)

    def decode(
        self,
        requests: tuple[tuple[int, bool, bool], ...],
        recover: RecoverSsmParams | None,
        *,
        wy: bool,
        hw: ResolvedHardwareEnv,
    ) -> tuple[LeafStageSpec, ...]:
        g = self.gdn
        k, v = align_up(g.dk, _CUBE_TILE), align_up(g.dv, _CUBE_TILE)
        record = self.record_bytes(recover) if recover else 0
        reads = sum(
            self.inputs(q, grouped=False) + self.state_bytes * initial for q, initial, _ in requests
        )
        writes = 0
        vector, epilogue = self.spec.gdn_decode_preprocess_work(), 0
        cube_flops = operands = accumulators = 0
        for q, initial, publish in requests:
            writes += q * _bytes(g.hv * g.dv, self.spec.dtype)
            if recover and q > 1:
                writes += q * record
                writes += self.state_bytes if recover.single_checkpoint and publish else 0
            elif publish:
                writes += q * self.state_bytes
            vector += self.conversion_ops(q, grouped=False)
            vector += k * g.dv * g.hv if initial and dtype_bytes(self.spec.state_dtype) < 4 else 0
            if wy and _WY_MIN_ROWS <= q <= _WY_MAX_ROWS:
                t = align_up(q, _CUBE_TILE)
                cube_flops += 4 * t * k * v * g.hv
                operands += 2 * (t * k + k * v) * g.hv
                accumulators += 2 * t * v * g.hv
                vector += g.hv * (q * (10 * k + v) + 4 * q * q * k + 2 * q * (q - 1))
                epilogue += g.hv * (4 * q * q * v + 4 * q * v)
            else:
                # Two state contractions, one decay, one rank-one FMA, delta, and casts.
                vector += q * g.hv * ((2 * (2 * k - 1) + 4 * k + 3) * g.dv + 6 * k + v)
        stages = [
            LeafStageSpec("load_recurrence", _load(reads)),
            LeafStageSpec("prepare_recurrence", _vector(vector)),
        ]
        if cube_flops:
            work = _cube(self.cube_dtype, cube_flops, operands, accumulators)
            stages.append(
                LeafStageSpec(
                    "wy_cube",
                    work,
                    caps=recurrent_cube_caps(work, hw, hw.microarch.value),
                    latency_ms=(hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0)) / 1e6,
                )
            )
            stages.append(LeafStageSpec("wy_epilogue", _vector(epilogue)))
        stages.append(LeafStageSpec("store_recurrence", _store(writes)))
        return tuple(stages)

    def record_bytes(self, recover: RecoverSsmParams) -> int:
        # The Qwen GDN record holds the value correction, key and one scalar decay in FP32.
        return recover.record_bytes_per_token or (self.gdn.dk + self.gdn.dv + 1) * 4 * self.gdn.hv


def _requests(spec: RecurrentKernelSpec, gdn: GdnParams) -> tuple[tuple[int, bool, bool], ...]:
    initial = spec.has_initial_state or (gdn.use_initial_state,) * len(spec.lengths)
    slots = tuple((index.value if index.present else None) for index in spec.cache_indices) or (None,) * len(spec.lengths)
    return tuple(
        (q, bool(seed), gdn.output_final_state)
        for q, seed, slot in zip(spec.lengths, initial, slots, strict=True)
        if q and (slot is None or slot >= 0)
    )


@dataclass(frozen=True, slots=True)
class _DecodeTile:
    value_step: int
    ub_bytes: int


def _decode_tile(spec: RecurrentKernelSpec, hw: ResolvedHardwareEnv) -> _DecodeTile:
    """RecurrentGatedDeltaRule host CalUbSize and Arch35 InitLocalBuffers."""
    g = spec.gdn.value
    k, v, heads = (align_up(axis, VECTOR_LANE_ALIGNMENT) for axis in (g.dk, g.dv, g.hv))
    state_item = _bytes(1, spec.state_dtype)
    available = hw.microarch.value.ub_bytes
    if hw.soc_arch == "A5":
        # Two state inputs, one output. State and matvec scratch each take
        # 32 KiB, Q/K/V, gate and output 16 KiB each, reductions 2 KiB.
        per_state = _STATE_TILE_ELEMENTS * state_item
        queues = _ARCH35_STATE_SLOTS * per_state + _ARCH35_SCRATCH_BYTES
        if queues > available:
            raise ValueError("gdn_decode_ub_capacity")
        return _DecodeTile(state_value_step(k), queues)
    # The scalar-gate Arch22 template reserves one eight-token input block
    # for Q/K/V, gamma, beta and their FP32 expansions. Remaining UB holds
    # two state queues and the FP32 state, product, delta and output tiles.
    fixed = _ARCH22_RESERVED_BYTES + _NATIVE_DECODE_MAX_ROWS * ((2 * k + v) * _ARCH22_INPUT_BYTES + heads * _ARCH22_GATE_BYTES)
    per_column = (2 * state_item + 2 * FP32_BYTES) * k + _ARCH22_COLUMN_SCRATCH
    lanes = 32 // FP32_BYTES
    max_value = (available - fixed) // (per_column * lanes) * lanes
    if max_value < lanes:
        raise ValueError("gdn_decode_ub_capacity")
    step = align_up(ceil(g.dv / ceil(g.dv / max_value)), lanes)
    return _DecodeTile(step, available - _ARCH22_RESERVED_BYTES)


@dataclass(frozen=True, slots=True)
class _NativeDecodeContext:
    hw: ResolvedHardwareEnv
    arch: DieMicroarchSpec
    arch35: bool
    ak: int
    av: int
    state_dtype: str
    act_dtype: str
    state_item: int
    act_item: int
    gate_item: int
    beta_item: int
    load_bw: Slot[float]
    store_bw: Slot[float]
    hbm_read_base: float
    hbm_write_base: float
    alu_rate: float
    sfu_rate: float
    reduction_rate: float
    cast_rate: float
    barrier: float
    load_flag: float
    store_flag: float
    register_pipes: frozenset[str]


def _resolve_native_decode_context(calc: _GdnWork, hw: ResolvedHardwareEnv) -> _NativeDecodeContext:
    g = calc.gdn
    arch = hw.microarch.value
    load_band = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
    store_band = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    barrier_band = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier_band.value if barrier_band.found else (1_000_000_000 / arch.clock_hz if arch.clock_hz else 0.0)
    return _NativeDecodeContext(
        hw=hw,
        arch=arch,
        arch35=hw.soc_arch == "A5",
        ak=align_up(g.dk, VECTOR_LANE_ALIGNMENT),
        av=align_up(g.dv, VECTOR_LANE_ALIGNMENT),
        state_dtype=calc.spec.state_dtype,
        act_dtype=calc.spec.dtype,
        state_item=_bytes(1, calc.spec.state_dtype),
        act_item=_bytes(1, calc.spec.dtype),
        gate_item=_bytes(1, g.gate_dtype),
        beta_item=_bytes(1, g.beta_dtype),
        load_bw=Slot.of(load_band.value) if load_band.found else EMPTY_SLOT,
        store_bw=Slot.of(store_band.value) if store_band.found else EMPTY_SLOT,
        hbm_read_base=hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9),
        hbm_write_base=hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(arch.hbm_write_gbps * 1e9),
        alu_rate=hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0),
        sfu_rate=hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0.0),
        reduction_rate=hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv").value_or(0.0),
        cast_rate=hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv").value_or(0.0),
        barrier=barrier_ns / 1e6,
        load_flag=(hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0)) / 1e6,
        store_flag=(hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0)) / 1e6,
        register_pipes=frozenset(pipe for pipe, _ in arch.pipe_rates_per_s),
    )


def _place_native_decode_stage(
    ctx: _NativeDecodeContext,
    name: str,
    work: ResourceWorkTerms,
    owners: tuple[int, ...],
    pipe: PipeName,
    latency: float = 0.0,
    *,
    reduction: int = 0,
    special: int = 0,
    casts: int = 0,
) -> LeafStageSpec:
    caps: tuple[PipeCapTerm, ...] = ()
    if pipe == "aiv":
        # Each owner executes the reduction and scale chain in order.
        ops = work.total_aiv_ops
        breakdown = (
            (ops - reduction - special - casts, ctx.alu_rate),
            (reduction, ctx.reduction_rate),
            (special, ctx.sfu_rate),
            (casts, ctx.cast_rate / FP32_BYTES),
        )
        if any(count < 0 for count, _ in breakdown):
            raise ValueError("gdn_vector_work_split")
        if ops and all(rate for count, rate in breakdown if count):
            seconds = sum(count / rate for count, rate in breakdown if count)
            caps = (PipeCapTerm("aiv", len(owners) * ops / seconds / 1000),)
    else:
        bandwidth = ctx.load_bw if pipe == "mte2_aiv" else ctx.store_bw
        if bandwidth.present:
            caps = (PipeCapTerm(pipe, bandwidth.value * len(owners) / 1000),)
        active_ratio = len(owners) / ctx.arch.aiv_count
        if pipe == "mte2_aiv" and work.hbm_read_bytes > 0:
            rate = ctx.hbm_read_base
            if name == "load_state_tile":
                row = int(work.hbm_read_bytes) // len(owners)
                gather = ctx.hw.gather_cold_bw(row)
                if gather.found:
                    rate = min(rate, gather.value)
            caps += (PipeCapTerm("hbm_r", rate * active_ratio / 1000),)
        elif pipe == "mte3" and work.hbm_write_bytes > 0:
            rate = ctx.hbm_write_base
            if name.endswith(".checkpoint"):
                row = int(work.hbm_write_bytes) // len(owners)
                scatter = ctx.hw.gather_cold_bw(row, scatter=True)
                if scatter.found:
                    rate = min(rate, scatter.value)
            caps += (PipeCapTerm("hbm_w", rate * active_ratio / 1000),)
    return LeafStageSpec(name, work, placement=(PipePlacement(pipe, owners),), latency_ms=latency,
                         caps=caps, keep_empty=True)


def _native_decode_ub_stage(
    ctx: _NativeDecodeContext,
    name: str,
    read_bytes: int,
    write_bytes: int,
    owners: tuple[int, ...],
) -> LeafStageSpec | None:
    if not ctx.arch35 or not owners:
        return None
    raw_terms: tuple[tuple[ExtendedPipeName, int], ...] = (
        ("ub_read_bytes", read_bytes),
        ("ub_write_bytes", write_bytes),
    )
    terms = tuple(
        PipeWorkTerm(pipe, amount, "bytes")
        for pipe, amount in raw_terms
        if amount and pipe in ctx.register_pipes
    )
    if not terms:
        return None
    caps = tuple(
        PipeCapTerm(term.pipe, ctx.arch.chip_pipe_rate(term.pipe, active_units=Slot.of(len(owners))) / 1000)
        for term in terms
    )
    placement = tuple(PipePlacement(term.pipe, owners) for term in terms)
    return LeafStageSpec(name, ResourceWorkTerms(extended=terms), caps=caps, placement=placement)


def _native_decode_state_tile_phase(
    ctx: _NativeDecodeContext,
    live: tuple[tuple[int, tuple[int, int, bool, bool]], ...],
    initial: tuple[int, ...],
    dk: int,
    start: int,
    width: int,
    *,
    fla_present: bool,
) -> WavePhaseSpec:
    state_bytes = _bytes(dk * width, ctx.state_dtype)
    warm = () if fla_present else initial
    tile_stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    if warm:
        tile_stages.append(_place_native_decode_stage(
            ctx, "load_state_tile", _load(len(warm) * state_bytes), warm, "mte2_aiv", ctx.load_flag + ctx.barrier,
        ))
        ub_load = _native_decode_ub_stage(
            ctx, "state_ub_load", len(warm) * ctx.ak * width * ctx.state_item,
            len(warm) * ctx.ak * width * FP32_BYTES, warm,
        )
        if ub_load is not None:
            tile_stages.append(ub_load)
            edges.append(SyncEdge("load_state_tile", ub_load.stage_id))
            previous_output: str | None = ub_load.stage_id
        else:
            previous_output = "load_state_tile"
    else:
        previous_output = None
    previous_checkpoint: str | None = None
    for token in range(max(q for _, (_, q, _, _) in live)):
        active = tuple(owner for owner, (_, q, _, _) in live if q > token)
        save = tuple(owner for owner, (_, q, _, publish) in live if q > token and publish)
        update, checkpoint, query, output = (
            f"{token}.{name}" for name in ("update", "checkpoint", "query_dot", "output")
        )
        query_ops = 2 * ctx.ak * width
        token_ops = token_vector_ops(ctx.ak, ctx.av, width)
        if start:
            token_ops -= token_vector_ops(ctx.ak, ctx.av, 0)
        # WB-08: A3 uses 11 PipeBarriers (8 update + 3 dot), A5 uses 8 (6 update + 2 dot).
        first = start == 0
        folds = len(active) * (ctx.ak - 1) * width
        updates = len(active) * (token_ops - query_ops)
        update_fences = _ARCH35_UPDATE_FENCES if ctx.arch35 else _ARCH22_UPDATE_FENCES
        query_fences = 2 if ctx.arch35 else _FLA_DOT_FENCES
        if fla_present and previous_checkpoint and not ctx.arch35:
            edges.append(SyncEdge(previous_checkpoint, update))
        tile_stages.append(_place_native_decode_stage(
            ctx, update, _vector(updates), active, "aiv", ctx.barrier * update_fences,
            reduction=folds, special=len(active) * ctx.ak if first else 0,
            casts=len(active) * (2 * ctx.ak + ctx.av) if first else 0,
        ))
        if previous_output:
            edges.append(SyncEdge(previous_output, update))
        if save:
            ub_store = _native_decode_ub_stage(
                ctx, f"{token}.state_ub_store", len(save) * ctx.ak * width * FP32_BYTES,
                len(save) * ctx.ak * width * ctx.state_item, save,
            )
            if ub_store is not None:
                tile_stages.append(ub_store)
                edges.append(SyncEdge(query if fla_present else update, ub_store.stage_id))
                tile_stages.append(_place_native_decode_stage(
                    ctx, checkpoint, _store(len(save) * state_bytes), save, "mte3", ctx.store_flag,
                ))
                edges.append(SyncEdge(ub_store.stage_id, checkpoint))
            else:
                tile_stages.append(_place_native_decode_stage(
                    ctx, checkpoint, _store(len(save) * state_bytes), save, "mte3", ctx.store_flag,
                ))
                edges.append(SyncEdge(query if fla_present else update, checkpoint))
            if previous_checkpoint:
                edges.append(SyncEdge(previous_checkpoint, checkpoint))
            previous_checkpoint = checkpoint
        tile_stages.extend((
            _place_native_decode_stage(
                ctx, query, _vector(len(active) * query_ops), active, "aiv",
                query_fences * ctx.barrier, reduction=folds, casts=len(active) * width,
            ),
            _place_native_decode_stage(
                ctx, output, _store(len(active) * _bytes(width, ctx.act_dtype)), active, "mte3", ctx.store_flag,
            ),
        ))
        edges.extend((SyncEdge(update, query), SyncEdge(query, output)))
        if save:
            edges.append(
                SyncEdge(checkpoint, output) if fla_present or ctx.arch35 else SyncEdge(output, checkpoint),
            )
        previous_output = query
    return WavePhaseSpec("state_tile", tuple(tile_stages), tuple(edges))


def _native_decode(
    calc: _GdnWork,
    requests: tuple[tuple[int, bool, bool], ...],
    hw: ResolvedHardwareEnv,
    stream: StreamOverlapContract, fla: Slot[FlaRecurrentGrid] = EMPTY_SLOT,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...]]:
    """Schedule native per-head state and window transfers with WB-08 barriers, UB copy, and active-core HBM scaling."""
    g = calc.gdn
    ctx = _resolve_native_decode_context(calc, hw)
    lengths = tuple(q for q, _, _ in requests)
    units = stream.aiv_core_partition or tuple(range(ctx.arch.aiv_count))
    if fla.present:
        window = fla.value.window
        # arch22::RunHead and arch35::Process always read the initial slot
        # once per sequence (1x) and publish state unconditionally per token (T_q x).
        queues = tuple(tuple(
            (seq, min(window, lengths[seq] - start), start == 0, True)
            for seq in assigned for start in range(0, lengths[seq], window)
        ) for assigned in fla.value.assignments)
    else:
        assignments = head_ownership(lengths, g.hv, min(len(units), len(requests) * g.hv))
        # WB-08: RecurrentGatedDeltaRule always reads state 1x per sequence and writes T_q x per token.
        queues = tuple(
            tuple((seq, requests[seq][0], True, True) for seq, count in segments for _ in range(count))
            for segments in assignments
        )
    step = g.dv if fla.present else _decode_tile(calc.spec, hw).value_step
    waves: list[TileWaveSpec] = []
    seen_core_batch: set[tuple[int, int]] = set()
    remaining_preprocess = calc.spec.gdn_decode_preprocess_work()
    remaining_head_tokens = sum(lengths) * g.hv
    for index in range(max(map(len, queues), default=0)):
        live = tuple((units[i], queue[index]) for i, queue in enumerate(queues) if index < len(queue))
        owners = tuple(owner for owner, _ in live)
        token_heads = sum(q for _, (_, q, _, _) in live)
        # Q/K/V are loaded once, then reused by the remaining V tiles.
        input_stages: list[LeafStageSpec] = []
        input_edges: list[SyncEdge] = []
        if not ctx.arch35 and not fla.present:
            # Arch22 CopyInGamaBeta loads the full NV width once per (AIV, batch).
            gb_owners: list[int] = []
            gb_bytes = 0
            for owner, (seq_i, q, _, _) in live:
                if (owner, seq_i) not in seen_core_batch:
                    seen_core_batch.add((owner, seq_i))
                    gb_owners.append(owner)
                    gb_bytes += q * g.hv * (ctx.gate_item + ctx.beta_item)
            if gb_owners and gb_bytes:
                input_stages.append(_place_native_decode_stage(
                    ctx, "gama_beta_load", _load(gb_bytes), tuple(gb_owners), "mte2_aiv", ctx.load_flag,
                ))
            inputs = token_heads * (QK_INPUT_COUNT * g.dk + g.dv) * ctx.act_item
        else:
            inputs = calc.inputs(token_heads, grouped=False) // g.hv
        loads = _place_native_decode_stage(
            ctx, "load_head_inputs", _load(inputs), owners, "mte2_aiv",
            ctx.load_flag + (ctx.barrier if ctx.arch35 else 0.0),
        )
        input_stages.append(loads)
        if len(input_stages) > 1:
            input_edges.append(SyncEdge(input_stages[0].stage_id, loads.stage_id))
        preprocess_ops = remaining_preprocess * token_heads // remaining_head_tokens
        remaining_preprocess -= preprocess_ops
        remaining_head_tokens -= token_heads
        if preprocess_ops:
            preprocess = _place_native_decode_stage(
                ctx, "normalize_qk_and_compute_gates", _vector(preprocess_ops), owners, "aiv",
            )
            input_stages.append(preprocess)
            input_edges.append(SyncEdge(loads.stage_id, preprocess.stage_id))
        initial = tuple(owner for owner, (_, _, seed, _) in live if seed)
        if fla.present and initial:
            state = _place_native_decode_stage(
                ctx, "load_state_tile", _load(len(initial) * _bytes(g.dk * g.dv, ctx.state_dtype)),
                initial, "mte2_aiv", ctx.load_flag,
            )
            ub_load = _native_decode_ub_stage(
                ctx, "state_ub_load", len(initial) * ctx.ak * g.dv * ctx.state_item,
                len(initial) * ctx.ak * g.dv * FP32_BYTES, initial,
            )
            prefix_stages: list[LeafStageSpec] = [state]
            prefix_edges: list[SyncEdge] = []
            if ub_load is not None:
                prefix_stages.append(ub_load)
                prefix_edges.append(SyncEdge(state.stage_id, ub_load.stage_id))
                prefix_edges.append(SyncEdge(ub_load.stage_id, input_stages[0].stage_id))
            else:
                prefix_edges.append(SyncEdge(state.stage_id, input_stages[0].stage_id))
            input_stages = [*prefix_stages, *input_stages]
            input_edges = [*prefix_edges, *input_edges]
        input_phase = WavePhaseSpec("inputs", tuple(input_stages), tuple(input_edges))
        waves.append(TileWaveSpec(len(waves), (0,), (input_phase,), slots_depth=1))
        for start in range(0, g.dv, step):
            phase = _native_decode_state_tile_phase(
                ctx, live, initial, g.dk, start, min(step, g.dv - start), fla_present=fla.present,
            )
            waves.append(TileWaveSpec(len(waves), (0,), (phase,), slots_depth=1))
    return (), tuple(waves)


def _prefill(
    calc: _GdnWork, requests: tuple[tuple[int, bool, bool], ...], chunk: int,
    hw: ResolvedHardwareEnv, stream: StreamOverlapContract,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...]]:
    initial = sum(calc.state_bytes for _, seed, _ in requests if seed)
    final = sum(calc.state_bytes for _, _, publish in requests if publish)
    profiles = Counter(requests)
    waves: list[TileWaveSpec] = []
    setup = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0)) / 1e6
    sync = (hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0)) / 1e6
    for (length, seed, publish), count in profiles.items():
        chunks = (length + chunk - 1) // chunk
        tail = length - (chunks - 1) * chunk
        phases = (
            ((tail, seed, publish, 1),)
            if chunks == 1
            else (
                (chunk, seed, True, 1),
                (chunk, True, True, chunks - 2),
                (tail, True, publish, 1),
            )
        )
        for rows, has_state, write_state, repeats in phases:
            if repeats:
                phase = calc.chunk(
                    rows,
                    has_state,
                    write_state,
                    count=count,
                    hw=hw,
                    fixpipe_setup_ms=setup,
                    paired_sync_ms=sync,
                )
                # This phase represents the aggregate of all heads with this request shape.
                waves.append(TileWaveSpec(len(waves), (0,), (phase,), wave_repeats=repeats))
    # Reads precede the waves, while final bank stores follow the last update.
    reads = (
        (LeafStageSpec("load_initial_state", _load(initial), stream_id=stream.stream_id),)
        if initial
        else ()
    )
    if final:
        phase = WavePhaseSpec("publish", (LeafStageSpec("store_final_state", _store(final)),))
        waves.append(TileWaveSpec(len(waves), (0,), (phase,), slots_depth=1))
    return reads, tuple(waves)


def _native_wy_prefill(
    calc: _GdnWork, requests: tuple[tuple[int, bool, bool], ...],
    hw: ResolvedHardwareEnv, stream: StreamOverlapContract,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...]]:
    """Arch35 WY keeps each request/head on the same AIC and its two AIVs."""
    arch = hw.microarch.value
    vector_units = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    pairs = tuple(
        (core, tuple(range(core * ARCH35_GDN_AIVS_PER_HEAD, (core + 1) * ARCH35_GDN_AIVS_PER_HEAD)))
        for core in range(arch.aic_count)
        if core in (stream.aic_core_partition or range(arch.aic_count))
    )
    pairs = tuple((core, lanes) for core, lanes in pairs if set(lanes) <= set(vector_units))
    if not pairs:
        raise ValueError("gdn_prefill_requires_paired_cube_vector_owners")
    fix = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0)) / 1e6
    sync = (hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0)) / 1e6
    barrier = (hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0)) / 1e6
    g = calc.gdn
    phases: list[TileWaveSpec] = []
    for start in range(0, len(requests) * g.hv, len(pairs)):
        cohort = tuple(requests[task // g.hv] for task in range(start, min(start + len(pairs), len(requests) * g.hv)))
        heads = len(cohort)
        seed = sum(initial for _, initial, _ in cohort)
        publish = sum(final for _, _, final in cohort)
        representative = (pairs[0][0],)
        if seed:
            seeded_lanes = tuple(lane for (_, initial, _), (_, lanes) in
                                 zip(cohort, pairs[:heads], strict=True) if initial for lane in lanes)
            work = _load(seed * calc.state_bytes // g.hv)
            stage = LeafStageSpec("load_initial_state", work, placement=(PipePlacement("mte2_aiv", seeded_lanes),))
            phases.append(TileWaveSpec(len(phases), representative, (WavePhaseSpec("initial", (stage,)),),
                                       slots_depth=1))

        # Every chunk on a head is state-dependent. Compact runs with the same
        # active heads and chunk widths, including a separate predicated tail.
        ends = set()
        for length, _, _ in cohort:
            full, tail = divmod(length, GDN_CHUNK64_TOKENS)
            if full:
                ends.add(full)
            if tail:
                ends.add(full + 1)
        previous = 0
        for end in sorted(ends):
            rows = tuple(min(GDN_CHUNK64_TOKENS, length - previous * GDN_CHUNK64_TOKENS) for length, _, _ in cohort)
            phase = _native_wy_chunk(calc, rows, pairs[:heads], hw, fix, sync)
            # Stage placements carry the aggregate cohort. A template per owner
            # would replicate the already-aggregated work.
            phases.append(TileWaveSpec(len(phases), representative, (replace(phase, repeat_count=end - previous),), wave_repeats=1))
            previous = end
        if publish:
            final_lanes = tuple(lane for (_, _, final), (_, lanes) in
                                zip(cohort, pairs[:heads], strict=True) if final for lane in lanes)
            work = _store(publish * calc.state_bytes // g.hv)
            stage = LeafStageSpec("store_final_state", work, placement=(PipePlacement("mte3", final_lanes),))
            phases.append(TileWaveSpec(len(phases), representative, (WavePhaseSpec("final", (stage,)),),
                                       slots_depth=1))
    if not phases:
        return (), ()
    # The persistent mixed kernel enters and drains through SyncAll.
    join = LeafStageSpec("prefill_barrier", latency_ms=barrier, keep_empty=True)
    phases.append(TileWaveSpec(len(phases), (0,), (WavePhaseSpec("drain", (join,)),), slots_depth=1))
    return (join,), tuple(phases)


def _native_wy_chunk(
    calc: _GdnWork, rows: tuple[int, ...], pairs: tuple[tuple[int, tuple[int, ...]], ...],
    hw: ResolvedHardwareEnv, fix: float, sync: float,
) -> WavePhaseSpec:
    # ops-transformer/.../arch35/chunk_gated_delta_rule_arch35.h:28-47.
    # Physical panels are fixed at C=64, D=128, including a masked tail.
    g = calc.gdn
    live = tuple((width, core, lanes) for width, (core, lanes) in zip(rows, pairs, strict=True) if width > 0)
    heads = len(live)
    aics = tuple(core for _, core, _ in live)
    aivs = tuple(lane for _, _, lanes in live for lane in lanes)
    t, d = GDN_CHUNK64_TOKENS, GDN_REF_HEAD_DIM
    elem = _bytes(1, calc.spec.dtype)
    token_heads = sum(width for width, _, _ in live)
    # Cube loads Q/K independently of the AIV gate/normalization pass.
    cube_read = 2 * token_heads * g.dk * elem
    vector_read = token_heads * (
        (2 * g.dk + g.dv) * elem + _bytes(1, g.beta_dtype) + ARCH35_GDN_AIVS_PER_HEAD * _bytes(1, g.gate_dtype)
    )
    gate = inverse = cast_r = update = 0
    for width, _, _ in live:
        gate_ops, inverse_ops, cast_ops, update_ops = arch35_gdn_vf_vector_ops(width, d, d)
        gate += gate_ops
        inverse += inverse_ops
        cast_r += cast_ops
        update += update_ops
    load_setup = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0)) / 1e6
    alu_rate_band = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    alu_rate = alu_rate_band.value if alu_rate_band.found else None
    fix_rate_band = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    fix_rate = fix_rate_band.value if fix_rate_band.found else None

    def vector(name: str, ops: int, *, load: int = 0, pack: int = 0) -> LeafStageSpec:
        work = replace(_vector(ops), mte2_aiv_bytes=load, mte3_bytes=pack, hbm_read_bytes=load)
        terms: tuple[tuple[PipeName, int], ...] = (("aiv", ops), ("mte2_aiv", load), ("mte3", pack))
        placement = tuple(PipePlacement(pipe, aivs) for pipe, amount in terms if amount)
        caps = (PipeCapTerm("aiv", alu_rate * len(aivs) / 1000),) if alu_rate and ops else ()
        return LeafStageSpec(name, work, placement=placement, caps=caps)

    def cube(
        name: str, flops: int, operands: int, result_bytes: int, *, reads: int = 0, writes: int = 0,
    ) -> LeafStageSpec:
        work = replace(_cube(calc.cube_dtype, heads * flops, heads * operands, 0),
                       fixpipe_bytes=heads * result_bytes, mte2_aic_bytes=reads,
                       hbm_read_bytes=reads, hbm_write_bytes=writes)
        terms: tuple[tuple[PipeName, int], ...] = (
            ("aic", flops), ("mte1", operands), ("fixpipe", result_bytes), ("mte2_aic", reads),
        )
        placement = tuple(PipePlacement(pipe, aics) for pipe, amount in terms if amount)
        caps = (PipeCapTerm("fixpipe", fix_rate * heads / 1000),) if fix_rate and result_bytes else ()
        return LeafStageSpec(name, work, latency_ms=fix, placement=placement, caps=caps)

    def handoff(name: str) -> LeafStageSpec:
        return LeafStageSpec(name, latency_ms=sync, keep_empty=True)

    def load_setup_stage(name: str, transfers: int) -> LeafStageSpec:
        return LeafStageSpec(name, latency_ms=transfers * load_setup, keep_empty=True)

    half = t // ARCH35_GDN_AIVS_PER_HEAD
    merge_flops = 2 * half**2 * half
    # Credits with a producer/consumer dependency. The phase can overlap
    # independent gate/score work and the previous chunk's state epilogue.
    stages = (
        load_setup_stage("score_load_setup", _CUBE_SCORE_LOADS),
        cube("gram_and_qk", 4 * t * t * d, _CUBE_SCORE_OPERANDS * t * d, 2 * t * t * elem, reads=cube_read),
        vector("gate_and_operands", gate, load=vector_read),
        vector("pack_prefix_transforms", 0, pack=heads * _GDN_PREFIX_OPERANDS * t * d * elem),
    )
    transition = (
        handoff("prefix_scores_ready"),
        vector("mask_and_diagonal_inverse", inverse, pack=heads * 2 * t * t * elem),
        handoff("inverse_inputs_ready"),
        load_setup_stage("inverse_left_load_setup", 2),
        cube("inverse_left_product", merge_flops, 2 * half**2, half**2 * elem),
        load_setup_stage("inverse_right_load_setup", 2),
        cube("inverse_right_product", merge_flops, 2 * half**2, half**2 * elem),
        load_setup_stage("wy_load_setup", 2 * 2),
        cube("wy_products", 4 * t * t * d, 2 * t * t + 2 * t * d, t * d * elem),
        load_setup_stage("shared_state_load_setup", _CUBE_SCORE_OPERANDS),
        cube("residual_and_output_state", 4 * t * d * d, d * d + 2 * t * d, t * d * FP32_BYTES),
        handoff("residual_ub_ready"),
        vector("pack_residual", cast_r, pack=heads * t * d * elem),
        handoff("residual_l1_ready"),
        load_setup_stage("state_delta_load_setup", 2),
        cube("state_delta", 2 * t * d * d, 2 * t * d, d * d * _bytes(1, calc.spec.state_dtype)),
    )
    epilogue = (
        load_setup_stage("output_load_setup", 2),
        cube("output_product", 2 * t * t * d, t * t + t * d, t * d * elem, writes=token_heads * g.dv * elem),
        handoff("state_delta_ready"),
        vector("state_update", update, pack=heads * d * d * elem),
        handoff("state_ready"),
    )
    edges = (
        SyncEdge("score_load_setup", "gram_and_qk"),
        SyncEdge("gram_and_qk", "prefix_scores_ready"),
        SyncEdge("gate_and_operands", "pack_prefix_transforms"),
        SyncEdge("pack_prefix_transforms", "mask_and_diagonal_inverse"),
        *_chain(transition),
        SyncEdge("state_delta", "state_delta_ready"),
        SyncEdge("state_delta_ready", "state_update"),
        SyncEdge("state_update", "state_ready"),
        SyncEdge("state_delta", "output_load_setup"),
        SyncEdge("output_load_setup", "output_product"),
        SyncEdge("state_ready", "shared_state_load_setup", "loop_lag", 1),
    )
    return WavePhaseSpec("native_wy_chunk", (*stages, *transition, *epilogue), edges)


_STANDALONE_GDN_IDS = frozenset({
    "gdn_prepare", "chunk_scaled_dot_kkt_fwd_kernel", "recompute_w_u_fwd_kernel",
    "merge_16x16_to_64x64_inverse_kernel", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_fwd_kernel_o", cann_symbols.TriangularSolve,
})


def _chunk_pairs(lengths: Sequence[int], chunk: int) -> int:
    return sum((q // chunk) * chunk * chunk + (q % chunk) ** 2 for q in lengths)


def _standalone_cube_precision(dtype: DTypeCode) -> ComputePrecision:
    if dtype == DTypeCode.FP16:
        return "fp16"
    if dtype == DTypeCode.FP32:
        return "fp32"
    return "bf16"


def _standalone_gdn_geometry(op: PhysicalKernelOp, implementation: str) -> tuple[ResourceWorkTerms, int]:
    """Derive exact arithmetic, Cube/MTE1/Fixpipe/HBM work and grid blocks for standalone GDN/KDA prefill kernels."""
    spec = op.spec
    if spec.kind != "recurrent":
        raise ValueError("standalone_gdn_requires_recurrent_spec")
    if any(q < 0 for q in spec.lengths):
        raise ValueError("gdn_kernel_invalid_geometry")
    if implementation not in _STANDALONE_GDN_IDS:
        raise ValueError(f"standalone_gdn_implementation_unsupported:{implementation}")
    kda_allowed = implementation in {"recompute_w_u_fwd_kernel", "merge_16x16_to_64x64_inverse_kernel", cann_symbols.TriangularSolve}
    if not (spec.gdn.present or (kda_allowed and spec.kda.present)):
        raise ValueError("gdn_kernel_requires_gdn_params")
    rows = sum(spec.lengths)
    if not rows:
        return ResourceWorkTerms(), 0
    item = element_bytes(spec.dtype)
    precision: ComputePrecision = _standalone_cube_precision(spec.dtype)
    mte1 = fixpipe = cube_read = vec_read = 0
    blocks = 1
    if implementation == "recompute_w_u_fwd_kernel":
        # wy_fast.py loads A, v, k into FP32 and executes IEEE FP32 tl.dot (allow_tf32=False).
        precision = "fp32"
        if spec.kda.present:
            kda = spec.kda.value
            heads, dk, dv, chunk = kda.heads, kda.dk, kda.dv, kda.chunk_size
            products, wy_key_tensors, vec_ops = _KDA_PRODUCT_COUNT, _KDA_WY_KEY_TENSORS, _KDA_WY_OPS_PER_ELEMENT
            gate_beta_bytes = 0
        else:
            g = spec.gdn.value
            heads, dk, dv, chunk = g.hv, g.dk, g.dv, g.chunk_size
            products, wy_key_tensors, vec_ops = 1, 1, 0
            gate_beta_bytes = rows * heads * (element_bytes(g.gate_dtype) + element_bytes(g.beta_dtype))
        pairs = _chunk_pairs(spec.lengths, chunk)
        blocks = sum(ceil_div(q, chunk) for q in spec.lengths)
        wy_width = wy_key_tensors * dk + dv
        flops = _FLOPS_PER_MAC * pairs * heads * (dk + dv)
        vector = rows * heads * (QK_INPUT_COUNT * dk + dv) * vec_ops
        cube_read = (products * pairs + rows * wy_width) * heads * item
        vec_read = gate_beta_bytes
        read = cube_read + vec_read
        write = rows * heads * wy_width * item
        mte1 = (products * pairs + rows * wy_width) * heads * FP32_BYTES
        fixpipe = rows * heads * wy_width * FP32_BYTES
    elif implementation in {"merge_16x16_to_64x64_inverse_kernel", cann_symbols.TriangularSolve}:
        flops, vector = spec.triangular_solve_work()
        if spec.kda.present:
            kda = spec.kda.value
            blocks = sum(ceil_div(q, kda.chunk_size) for q in spec.lengths) * kda.heads
            read = write = _chunk_pairs(spec.lengths, kda.chunk_size) * kda.heads * _KDA_SOLVE_BYTES_PER_PAIR
        else:
            g = spec.gdn.value
            blocks = sum(ceil_div(q, g.chunk_size) for q in spec.lengths) * g.hv
            read = rows * g.chunk_size * g.hv * FP32_BYTES
            write = _chunk_pairs(spec.lengths, g.chunk_size) * g.hv * QK_INPUT_COUNT
        cube_read, vec_read = (read, 0) if flops else (0, read)
        mte1 = read if flops else 0
        fixpipe = write if flops else 0
    else:
        g = spec.gdn.value
        chunk = g.chunk_size
        chunks = sum(ceil_div(q, chunk) for q in spec.lengths)
        key_width, value_width, state_elems = g.hk * g.dk, g.hv * g.dv, g.hv * g.dk * g.dv
        if implementation == "gdn_prepare":
            blocks = chunks * g.hv
            flops = _FLOPS_PER_MAC * chunks * chunk * chunk * (key_width + g.hv * (g.dk + g.dv))
            vector = (
                rows * (QK_INPUT_COUNT * key_width * _GDN_L2_NORM_OPS + g.hv * (g.dk + g.dv) * _GDN_PREPARE_SCALE_OPS)
                + chunks * g.hv * (chunk * _GDN_GATE_CUMSUM_OPS + chunk * chunk * _GDN_CAUSAL_DECAY_OPS + _GDN_CHUNK32_INVERSE_OPS)
            )
            cube_read = rows * (key_width + g.hv * (g.dk + g.dv)) * item
            vec_read = rows * (QK_INPUT_COUNT * key_width * item + value_width * item + g.hv * (FP32_BYTES + item))
            read = cube_read + vec_read
            write = rows * (QK_INPUT_COUNT * g.hk * (g.dk * item + FP32_BYTES) + g.hv * (FP32_BYTES + chunk * item))
            mte1 = cube_read
            fixpipe = rows * chunk * g.hv * FP32_BYTES
        elif implementation == "chunk_scaled_dot_kkt_fwd_kernel":
            # chunk_scaled_dot_kkt.py loads 1x K (then computes K @ K^T) plus beta and g_cumsum.
            blocks = chunks * g.hv
            flops, vector = spec.gdn_chunk_products_work()
            cube_read = rows * g.hv * g.dk * item
            vec_read = rows * g.hv * (element_bytes(g.beta_dtype) + element_bytes(g.gate_dtype))
            read = cube_read + vec_read
            write = rows * chunk * g.hv * FP32_BYTES
            mte1 = QK_INPUT_COUNT * cube_read
            fixpipe = write
        elif implementation == "chunk_gated_delta_rule_fwd_kernel_h_blockdim64":
            blocks = len(spec.lengths) * g.hv
            if spec.variant == "gdn_prefill_chunk32":
                gqa = g.hv // g.hk
                group = min(_GDN_MAX_TASK_GROUP_HEADS, gqa, ceil_div(len(spec.lengths) * g.hv, _GDN_CHUNK32_AIC_CORES))
                flops, vector = spec.gdn_chunk32_state_work()
                cube_read = (rows * (key_width * ceil_div(gqa, group) + g.hv * (g.dk + g.dv)) + chunks * state_elems) * item
                vec_read = len(spec.lengths) * state_elems * FP32_BYTES + rows * (value_width * item + g.hv * FP32_BYTES)
                read = cube_read + vec_read
                write = len(spec.lengths) * state_elems * FP32_BYTES + chunks * state_elems * item + rows * value_width * item
                mte1 = cube_read
                fixpipe = (chunks * state_elems + rows * value_width) * FP32_BYTES
            else:
                # chunk_delta_h.py loads h0 once per seeded sequence (1x, not chunks x),
                # stores per-chunk h in k's dtype (BF16), and writes final FP32 state once.
                state_bytes = state_elems * element_bytes(spec.state_dtype)
                reqs = _requests(spec, g)
                init_seqs = sum(1 for _, seed, _ in reqs if seed)
                final_seqs = sum(1 for _, _, publish in reqs if publish)
                flops = _PREFILL_OPS_PER_STATE_ELEMENT * rows * state_elems
                vector = rows * g.hv * QK_INPUT_COUNT * (1 + g.dv) + chunks * QK_INPUT_COUNT * state_elems
                cube_read = rows * g.hv * (QK_INPUT_COUNT * g.dk + g.dv) * item
                vec_read = init_seqs * state_bytes + rows * g.hv * element_bytes(g.gate_dtype)
                read = cube_read + vec_read
                write = chunks * state_elems * item + final_seqs * state_bytes + rows * g.hv * g.dv * item
                mte1 = cube_read + chunks * state_elems * item
                fixpipe = (rows * g.hv * g.dv + chunks * state_elems) * FP32_BYTES
        else:  # chunk_fwd_kernel_o
            blocks = ceil_div(g.dv, DEFAULT_VALUE_TILE) * len(spec.lengths) * g.hv
            if spec.variant == "gdn_prefill_chunk32":
                gqa = g.hv // g.hk
                group = min(_GDN_MAX_TASK_GROUP_HEADS, gqa)
                chunk_pairs = chunks * g.hv * chunk * chunk
                flops = _FLOPS_PER_MAC * (chunk_pairs * g.dk + chunks * chunk * state_elems + rows * value_width * chunk)
                vector = chunk_pairs * _GDN_CAUSAL_DECAY_OPS + rows * value_width * _GDN_OUTPUT_FUSE_OPS
                cube_read = (QK_INPUT_COUNT * key_width * ceil_div(gqa, group) * rows + chunks * state_elems + rows * value_width) * item
                vec_read = rows * g.hv * FP32_BYTES
                read = cube_read + vec_read
                write = rows * value_width * item
                mte1 = cube_read
                fixpipe = rows * value_width * FP32_BYTES
            else:
                # chunk_o.py reads BF16 per-chunk h produced by chunk_delta_h (not FP32 state_dtype).
                pairs = _chunk_pairs(spec.lengths, chunk)
                flops = _FLOPS_PER_MAC * (rows * state_elems + pairs * g.hv * (g.dk + g.dv))
                vector = pairs * g.hv
                cube_read = chunks * state_elems * item + rows * (QK_INPUT_COUNT * g.dk + g.dv) * g.hv * item
                vec_read = rows * g.hv * element_bytes(g.gate_dtype)
                read = cube_read + vec_read
                write = rows * g.hv * g.dv * item
                mte1 = cube_read + pairs * g.hv * item
                fixpipe = (QK_INPUT_COUNT * rows * g.hv * g.dv + pairs * g.hv) * FP32_BYTES
    work = ResourceWorkTerms(
        aic_flops=((precision, float(flops)),) if flops else (),
        aiv_ops=vector,
        mte1_bytes=float(mte1),
        fixpipe_bytes=float(fixpipe),
        mte2_aic_bytes=float(cube_read),
        mte2_aiv_bytes=float(vec_read),
        mte3_bytes=float(write),
        hbm_read_bytes=float(read),
        hbm_write_bytes=float(write),
    )
    return work, max(1, blocks)


def _standalone_gdn_stages(
    op: PhysicalKernelOp, implementation: str, hw: ResolvedHardwareEnv, stream: StreamOverlapContract,
) -> tuple[LeafStageSpec, ...]:
    """Attach explicit PipePlacement and active-core PipeCapTerms to standalone GDN/KDA prefill kernels."""
    work, blocks = _standalone_gdn_geometry(op, implementation)
    if work == ResourceWorkTerms():
        return ()
    arch = hw.microarch.value
    aic_units = stream.aic_core_partition or tuple(range(arch.aic_count))
    aiv_units = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    has_cube = bool(work.total_aic_flops)
    aic_owners = aic_units[:min(len(aic_units), blocks)] if has_cube else ()
    aiv_owners = aiv_units[:min(len(aiv_units), blocks * (ARCH35_GDN_AIVS_PER_HEAD if has_cube else 1))]
    placements: list[PipePlacement] = []
    if aic_owners:
        cube_terms: tuple[tuple[PipeName, float], ...] = (
            ("aic", work.total_aic_flops),
            ("mte1", work.mte1_bytes),
            ("fixpipe", work.fixpipe_bytes),
            ("mte2_aic", work.mte2_aic_bytes),
        )
        for pipe, amount in cube_terms:
            if amount > 0:
                placements.append(PipePlacement(pipe, aic_owners))
    if aiv_owners:
        vec_terms: tuple[tuple[PipeName, float], ...] = (
            ("aiv", work.total_aiv_ops),
            ("mte2_aiv", work.mte2_aiv_bytes),
            ("mte3", work.mte3_bytes),
        )
        for pipe, amount in vec_terms:
            if amount > 0:
                placements.append(PipePlacement(pipe, aiv_owners))

    caps: list[PipeCapTerm] = []
    if aic_owners:
        if work.mte1_bytes > 0:
            rate = arch.chip_pipe_rate("mte1", active_units=Slot.of(len(aic_owners)))
            for metric in ("l1_to_l0a_bytes_per_s_per_aic", "l1_to_l0b_bytes_per_s_per_aic"):
                measured = hw.primitive_band("P02_load_data", metric)
                if measured.found:
                    rate = min(rate, measured.value * len(aic_owners))
            caps.append(PipeCapTerm("mte1", rate / 1000))
        if work.fixpipe_bytes > 0:
            rate = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(len(aic_owners)))
            measured = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
            if measured.found:
                rate = min(rate, measured.value * len(aic_owners))
            caps.append(PipeCapTerm("fixpipe", rate / 1000))
        if work.mte2_aic_bytes > 0:
            cold_aic = hw.cold_aic_hbm_bw(len(aic_owners))
            aic_mte2 = cold_aic.value if cold_aic.found else arch.chip_pipe_rate(
                "mte2_aic", active_units=Slot.of(len(aic_owners)),
            )
            caps.append(PipeCapTerm("mte2_aic", aic_mte2 / 1000))
    if aiv_owners:
        if work.total_aiv_ops > 0:
            alu = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
            if alu.found:
                caps.append(PipeCapTerm("aiv", alu.value * len(aiv_owners) / 1000))
        if work.mte2_aiv_bytes > 0:
            load = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
            if load.found:
                caps.append(PipeCapTerm("mte2_aiv", load.value * len(aiv_owners) / 1000))
        if work.mte3_bytes > 0:
            store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
            if store.found:
                caps.append(PipeCapTerm("mte3", store.value * len(aiv_owners) / 1000))
    active_ratio = max(
        len(aic_owners) / arch.aic_count if aic_owners else 0.0,
        len(aiv_owners) / arch.aiv_count if aiv_owners else 0.0,
    )
    if work.hbm_read_bytes > 0 and active_ratio > 0:
        hbm_r = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
        if aic_owners and work.mte2_aic_bytes > 0:
            cold_aic = hw.cold_aic_hbm_bw(len(aic_owners))
            if cold_aic.found:
                hbm_r = min(hbm_r, cold_aic.value / active_ratio)
        caps.append(PipeCapTerm("hbm_r", hbm_r * active_ratio / 1000))
    if work.hbm_write_bytes > 0 and active_ratio > 0:
        hbm_w = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(arch.hbm_write_gbps * 1e9)
        caps.append(PipeCapTerm("hbm_w", hbm_w * active_ratio / 1000))
    return (LeafStageSpec("kernel", work, placement=tuple(placements), caps=tuple(caps)),)


def _state_transfer_work(op: PhysicalKernelOp) -> ResourceWorkTerms:
    """Derive state-transfer bytes from bound ports, physical tensors, or typed spec extents."""
    if op.input_ports or op.output_ports:
        read = float(sum(port.physical_bytes + port.scale_bytes for port in op.input_ports))
        write = float(sum(port.physical_bytes + port.scale_bytes for port in op.output_ports))
        return ResourceWorkTerms(mte2_aiv_bytes=read, mte3_bytes=write, hbm_read_bytes=read, hbm_write_bytes=write)
    if op.inputs or op.outputs:
        read = float(sum(tensor.physical_bytes + tensor.scale_bytes for tensor in op.inputs))
        write = float(sum(tensor.physical_bytes + tensor.scale_bytes for tensor in op.outputs))
        return ResourceWorkTerms(mte2_aiv_bytes=read, mte3_bytes=write, hbm_read_bytes=read, hbm_write_bytes=write)
    if op.spec.kind == "vector_norm" and op.spec.rows > 0 and op.spec.width > 0:
        read = float(op.spec.rows * op.spec.width * element_bytes(op.spec.input_dtype))
        write = float(op.spec.rows * op.spec.width * element_bytes(op.spec.output_dtype))
        return ResourceWorkTerms(mte2_aiv_bytes=read, mte3_bytes=write, hbm_read_bytes=read, hbm_write_bytes=write)
    return ResourceWorkTerms()


def _build(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: RecurrentKernelSpec,
    abi: ResolvedAbiCapability,
) -> LeafExecutionProgram:
    gdn = (spec.gdn.value if spec.gdn.present else None)
    if gdn is None:
        raise ValueError("gdn_kernel_requires_gdn_params")
    if min(gdn.hq, gdn.hk, gdn.hv, gdn.dk, gdn.dv) < 1 or any(q < 0 for q in spec.lengths):
        raise ValueError("gdn_kernel_invalid_geometry")
    if op.hccl_group.present:
        raise ValueError("gdn_collective_requires_separate_kernel")
    if not hw.microarch.present:
        raise ValueError("gdn_requires_resolved_microarchitecture")
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    flags = abi.active_feature_flags
    calc = _GdnWork(
        spec,
        gdn,
        _matrix_dtype(spec, gdn, hw),
        frozenset(port.port_name for port in op.input_ports if port.onchip_ub_resident),
        abi.aclnn_symbol in {CHUNK_GDN_FWD_ABI, CANN_GDN_ABI, cann_symbols.ChunkGatedDeltaRuleArch22}
        and hw.soc_arch in {"A2", "A3"},
    )
    requests = _requests(spec, gdn)
    waves: tuple[TileWaveSpec, ...] = ()
    workspace = op.workspace_bytes
    ub = 0
    pool: Literal["none", "ssm_state"] = "none"
    persistent = 0
    if spec.variant in {"gdn_prefill_chunk64", "gdn_prefill_chunk32"}:
        chunk = GDN_CHUNK32_TOKENS if spec.variant == "gdn_prefill_chunk32" else GDN_CHUNK64_TOKENS
        if (
            gdn.chunk_size != chunk
            or gdn.bt != chunk
            or abi.aclnn_symbol in {RECURRENT_GDN_ABI, FLA_GDN_ABI}
            or (chunk == GDN_CHUNK32_TOKENS and (hw.soc_arch != "A5" or "gdn_chunk32_prefill" not in flags))
        ):
            raise ValueError("gdn_prefill_chunk_binding_mismatch")
        native_wy = (hw.soc_arch == "A5" and chunk == GDN_CHUNK64_TOKENS and
                     abi.implementation_id == "gdn_prefill_arch35" and
                     (gdn.dk, gdn.dv) == (GDN_REF_HEAD_DIM, GDN_REF_HEAD_DIM) and
                     spec.dtype in {"bf16", "bfloat16"} and not (gdn.save_matrices or gdn.save_intermediate_state))
        stages, waves = (
            _native_wy_prefill(calc, requests, hw, stream) if native_wy
            else _prefill(calc, requests, chunk, hw, stream)
        )
        if calc.stage_through_gm:
            spill_width = FP32_BYTES if calc.cube_dtype == "hf32" else 2
            peak_spill_bytes = gdn.hv * chunk * (gdn.dk + 2 * gdn.dv) * spill_width
            workspace = max(workspace, peak_spill_bytes)
    elif spec.variant in {"gdn_decode", "recover_ssm_verify"}:
        if abi.aclnn_symbol == CHUNK_GDN_FWD_ABI:
            raise ValueError("gdn_recurrent_chunk_abi_mismatch")
        recover = (spec.recover_ssm.value if spec.recover_ssm.present else None) if spec.variant == "recover_ssm_verify" else None
        wy = "wy_cube_speculative_verify" in flags
        if spec.variant == "recover_ssm_verify":
            step: SpeculativeStepContract | None = (spec.speculative.value if spec.speculative.present else None)
            if (
                recover is None
                or step is None
                or not step.recover_ssm_enabled
                or step.step_role != "target_verify"
                or step.num_speculative_tokens == 0
            ):
                raise ValueError("gdn_verify_requires_recover_ssm_contract")
            if (recover.align_mode == "mrv2_aligned") != step.mrv2_aligned_ssm_copy:
                raise ValueError("gdn_verify_state_alignment_mismatch")
            if len(requests) > recover.max_num_seqs or any(
                q > step.verify_width for q, _, _ in requests
            ):
                raise ValueError("gdn_verify_capacity_exceeded")
            persistent = calc.record_bytes(recover) * recover.max_num_seqs * step.verify_width
            pool = "ssm_state"
        elif wy:
            raise ValueError("gdn_wy_requires_recover_ssm_verify")
        native_decode = (
            hw.soc_arch in {"A3", "A5"} and spec.variant == "gdn_decode"
            and abi.aclnn_symbol in {RECURRENT_GDN_ABI, _GDN_DECODE_IMPL}
            and spec.dtype in {"bf16", "bfloat16"}
            and spec.state_dtype in {"fp32", "float32", "bf16", "bfloat16"}
            and max(gdn.dk, gdn.dv) <= _NATIVE_DECODE_MAX_DIM
            and max((q for q, _, _ in requests), default=0) <= _NATIVE_DECODE_MAX_ROWS
        )
        if requests and abi.aclnn_symbol == FLA_GDN_ABI:
            arch = hw.microarch.value
            grid = recurrent_grid(spec, aiv_count=len(stream.aiv_core_partition) or arch.aiv_count,
                                  ub_capacity=arch.ub_bytes, arch35=hw.soc_arch == "A5")
            ub = grid.ub_bytes
            stages, waves = _native_decode(calc, requests, hw, stream, Slot.of(grid))
        elif requests and native_decode:
            ub = _decode_tile(spec, hw).ub_bytes
            stages, waves = _native_decode(calc, requests, hw, stream)
        else:
            stages = calc.decode(requests, recover, wy=wy, hw=hw) if requests else ()
        if requests and abi.aclnn_symbol in {RECURRENT_GDN_ABI, FLA_GDN_ABI, _GDN_DECODE_IMPL}:
            index_reads = sum(
                port.physical_bytes for port in op.input_ports
                if port.port_name in {"actual_seq_lengths", "ssm_state_indices", "num_accepted_tokens", "A_log", "dt_bias"}
                and not port.onchip_ub_resident
            )
            if index_reads:
                stages = (LeafStageSpec("load_state_indices", _load(index_reads)), *stages)
    else:
        raise ValueError(f"gdn_kernel_variant_unsupported:{spec.variant}")
    return _program(op, hw, abi, stream, stages, waves, workspace, persistent, pool, ub=ub)


def _program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, abi: ResolvedAbiCapability, stream: StreamOverlapContract,
    stages: tuple[LeafStageSpec, ...], waves: tuple[TileWaveSpec, ...], workspace: int, persistent: int,
    pool: Literal["none", "ssm_state"], *, ub: int = 0,
) -> LeafExecutionProgram:
    stages = tuple(replace(stage, stream_id=stream.stream_id) for stage in stages)
    runs = ((stage, count) for wave in waves for stage, count in wave.stage_runs())
    total = _total((*((stage, 1) for stage in stages), *runs))
    cube_us = sum(
        flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, flops in total.aic_flops
    )
    compute_us = max(cube_us, total.vector_time_us(dict(hw.vector_peaks_tflops)),
                     recurrent_pipe_time_us(total, hw.microarch.value))
    r = total.hbm_read_bytes / (hw.microarch.value.hbm_read_gbps * 1000)
    w = total.hbm_write_bytes / (hw.microarch.value.hbm_write_gbps * 1000)
    alpha = hw.microarch.value.hbm_rw_alpha
    hbm_us = hbm_service_time(r, w, alpha)
    capture = op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel"))
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key,
        op.source_logical_ids,
        op.family,
        abi.implementation_id,
        abi.aclnn_symbol,
        "MIX" if total.total_aic_flops else "AIV",
        capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0, l_star_us=max(compute_us, hbm_us)),
        hw.primitive_binding.manifest_sha256,
        abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key,
        op.family,
        abi.implementation_id,
        "periodic_waves" if waves else "dag",
        total,
        lineage,
        stream,
        op.output_ports,
        stages,
        _chain(stages),
        tile_waves=waves,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=workspace, ub_peak_bytes=ub,
            l2_miss_bytes=int(total.hbm_read_bytes + total.hbm_write_bytes),
            hbm_read_bytes=int(total.hbm_read_bytes),
            hbm_write_bytes=int(total.hbm_write_bytes),
            persistent_delta_bytes=persistent,
            persistent_pool=pool,
        ),
        use_c11_wave_accel=bool(waves),
    )


@dataclass(frozen=True, slots=True)
class LinearAttentionLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        if (op.family != LINEAR_ATTENTION_DESCRIPTOR.family_name
                or abi.implementation_id not in LINEAR_ATTENTION_DESCRIPTOR.owned_implementation_ids):
            raise ValueError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}:{abi.implementation_id}")
        if not abi.active_feature_flags <= LINEAR_ATTENTION_DESCRIPTOR.declared_feature_flags:
            raise ValueError(f"leaf_feature_ownership_mismatch:{op.occurrence_key}")
        if abi.implementation_id in _STATE_TRANSFER_ABIS:
            if not hw.microarch.present or op.hccl_group.present:
                raise ValueError("standalone_gdn_requires_local_microarchitecture")
            if abi.aclnn_symbol != abi.implementation_id:
                raise ValueError("standalone_gdn_abi_mismatch")
            stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
            work = _state_transfer_work(op)
            stages = (LeafStageSpec("indexed_state_transfer", work),) if work != ResourceWorkTerms() else ()
            return _program(op, hw, abi, stream, stages, (), op.workspace_bytes, 0, "none")
        if abi.implementation_id in _STANDALONE_GDN_IDS:
            if not hw.microarch.present or op.hccl_group.present:
                raise ValueError("standalone_recurrent_requires_local_microarchitecture")
            stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
            standalone_stages = _standalone_gdn_stages(op, abi.implementation_id, hw, stream)
            return _program(op, hw, abi, stream, standalone_stages, (), op.workspace_bytes, 0, "none")
        if op.spec.kind != "recurrent":
            raise ValueError("gdn_kernel_requires_recurrent_spec")
        return _build(op, hw, op.spec, abi)


LINEAR_ATTENTION_DESCRIPTOR = LeafKernelDescriptor(
    family_name="linear_attention",
    supported_spec_kinds=frozenset({"recurrent", "vector_norm"}),
    owned_implementation_ids=frozenset(
        {
            "gdn_prefill_arch35",
            "gdn_prefill_fla_chunk64_external_qk_kv",
            _GDN_DECODE_IMPL,
            FLA_GDN_ABI,
            CHUNK_GDN_FWD_ABI,
        }
    ) | _STANDALONE_GDN_IDS | _STATE_TRANSFER_ABIS,
    kernel=LinearAttentionLeaf(),
    declared_feature_flags=frozenset(
        {
            "gdn_chunk32_prefill",
            "gdn_chunk64_prefill",
            "gdn_projection_multistream_overlap",
            "recurrent_decode_native_kernels",
            "fused_recover_ssm",
            "wy_cube_speculative_verify",
            "gdn_internal_prefill_checkpoints",
        }
    ),
    supports_periodic_waves=True,
    upstream_sources=(
        _CALLER_OPS_GDN_CHECKPOINT_PY.relative_path,
        _RECOVER_SSM_VERIFY.relative_path, _RECOVER_SSM_COMMIT.relative_path,
    ),
)
