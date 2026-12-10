# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Layout-realized kernel plan and its execution bindings.

[Role]
Bind executable kernels to tensor layouts, work capacities, and rank dependencies.
[Invariants]
Check semantic work, precision, and address coverage against executable bindings.
[Timeouts & Locks]
Plan validation is synchronous and requires no locks.
[Side-Effect Policy]
Plan construction and validation operate on in-memory IR.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from math import ceil, isfinite, prod
from types import MappingProxyType
from typing import Literal, get_args

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_ENTRY_PREFIX
from mindie_agent.contracts.stage_e_admission import (
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .affine_legalize import BitAffineLayout, check_authorized_bit_region
from .bindings import (
    DispatchEnvelopeSpec,
    DTypeCode,
    FabricTier,
    LinkSemantics,
    ModelingError,
    PortName,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    _require_dtype_code,
    _require_optional_dtype_code,
    _validate_admission_commitment,
    cached_canonical_sha256,
    canonical_sha256,
    parse_dtype_code,
    validate_executable_abi,
)
from .bindings import OccurrenceKey as OccurrenceKey
from .cache_abi import dtype_bytes
from .conservation import DeadObligationNodeError
from .domain_types import HostDmaRateEntry, SubmissionScheduleSpec
from .feature_plan import CaptureBoundaryPolicy, CaptureSegmentKey, ResolvedFeaturePlan, StepPhase
from .leaf_linkage import (
    CaptureEligibility,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
)
from .leaf_program import LeafExecutionProgram, MemoryFootprintDelta, ResourceWorkTerms
from .leaf_specs import (
    KDA_COMMIT_PLAN_OPS_PER_REQUEST,
    ROTARY_APPLY_ABIS,
    ROTARY_CACHE_ABIS,
    ROTARY_COEFFICIENT_PORTS,
    ROTARY_KEY_PORTS,
    ROTARY_PRECOMPUTE_ABI,
    ROTARY_SISO_ABI,
    AttentionKernelSpec,
    HyperConnKernelSpec,
    LeafKernelSpec,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    RecurrentKernelSpec,
    RouterTopkMode,
    SpecializedVectorAbi,
    VectorNormKernelSpec,
    attention_matrix_work,
    clipped_swiglu_passes,
    gdn_gate_work,
    gelu_work,
    group_quant_work,
    hyper_connection_gate_mix_work,
    index_score_selection_work,
    int8_dequant_ops_per_output,
    kda_gate_work,
    prolog_vector_work,
    reduction_sum_work,
    rms_work,
    rotary_geometry_work,
    rotary_key_head_count,
    router_topk_work,
    sequence_right_pad_work,
    sort32_topk_work,
    split_qkv_rotary_work,
)
from .linear_sharding import QuantFormatSpec
from .logical_graph import ParallelTopology, SpeculativeContract, logical_boundary_sha256
from .memory_ledger import ResidentMemoryLedger
from .op_contracts import FusedExpertTransportGeometry
from .op_contracts import PhysicalCaptureDeclaration as PhysicalCaptureDeclaration
from .op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, LogicalOpAttributes
from .op_enums import ExecutionPhase, KernelFamily
from .op_extended_contracts import MatrixExecutionDeclaration, RegionAddressRun
from .op_semantics import (
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from .subgraph_conservation import (
    MATRIX_WORK_KINDS,
    PrecisionTransition,
    SemanticWorkCapacity,
    SemanticWorkKind,
    SubgraphConservationReceipt,
    SubgraphDemandCoverage,
    SubgraphDemandEntry,
    SubgraphDemandLedger,
    SubgraphKernelSupply,
    SubgraphScaleDemand,
    active_group_scale_runs,
    verify_declared_work_and_scale_conservation,
    verify_post_lowering_work_conservation,
)
from .total_values import EMPTY_SLOT, Slot
from .window_lag import TerminalLagMode

_CACHE_INPUT_PORT_NAMES = frozenset({"key_cache", "value_cache"})
_REQUIRED_PERSISTENT_PORT_NAMES = _CACHE_INPUT_PORT_NAMES | {"gamma"}
_KEY_PORT_ROLES = frozenset({"k", "key", "out_k", "key_cache", "k_proj", "key_proj"})
_VALUE_PORT_ROLES = frozenset({"v", "value", "out_v", "value_cache", "v_proj", "value_proj"})

FUSED_MOE_IMPLEMENTATIONS = frozenset({
    "cann_megamoe_fusion", "dispatch_ffn_combine", "DispatchFFNCombineBF16",
})
_GROUPED_SWIGLU_EPILOGUE_ABIS = frozenset({
    cann_symbols.GroupedMatmulSwigluQuant, cann_symbols.GroupedMatmulSwigluQuantWeightNZ,
    cann_symbols.GroupedMatmulSwigluQuantV2, cann_symbols.GroupedMatmulSwigluQuantWeightNzV2,
})
_WORK_DTYPES: Mapping[DTypeCode, DTypeCode] = MappingProxyType({
    DTypeCode.MXFP8: DTypeCode.FP8_E4M3,
    DTypeCode.MXFP4: DTypeCode.FP4_E2M1,
})
_SCALE_FORMATS = MappingProxyType({"fp8_e8m0": "e8m0", "ue8m0": "e8m0", "mxfp8": "e8m0", "mxfp4": "e8m0"})
_QUANT_OPS_PER_ELEMENT = 4
_SILU_OPS_PER_ELEMENT = 5
_SWIGLU_OPS_PER_ELEMENT = 5
_CLAMPED_SWIGLU_OPS_PER_ELEMENT = 8
_REJECTION_VOCAB_TILE = 8192

ReplayOpKey = tuple[int, str]


@dataclass(frozen=True, slots=True)
class ReplayBurstPenalty:
    """Burst-turnaround byte penalty for one mutually exclusive stride domain."""

    domain: str
    min_stride_bytes: int
    max_stride_bytes: Slot[int]
    penalty_bytes: float
    evidence_id: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "domain": encode(self.domain),
            "evidence_id": encode(self.evidence_id),
            "max_stride_bytes": encode(self.max_stride_bytes),
            "min_stride_bytes": encode(self.min_stride_bytes),
            "penalty_bytes": encode(self.penalty_bytes),
        }


@dataclass(frozen=True, slots=True)
class ReplayPhysicsRecord:
    """DMA granularity, L2 geometry and HBM burst/row-open parameters."""

    sector_bytes: int
    burst_turn_penalty: tuple[ReplayBurstPenalty, ...]
    l2_line_bytes: int
    l2_sector_bytes: int
    hbm_burst_granule_bytes: int
    hbm_scatter_row_open_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "burst_turn_penalty": encode(self.burst_turn_penalty),
            "hbm_burst_granule_bytes": encode(self.hbm_burst_granule_bytes),
            "hbm_scatter_row_open_bytes": encode(self.hbm_scatter_row_open_bytes),
            "l2_line_bytes": encode(self.l2_line_bytes),
            "l2_sector_bytes": encode(self.l2_sector_bytes),
            "sector_bytes": encode(self.sector_bytes),
        }


@dataclass(frozen=True, slots=True)
class ReplayStars:
    """Device STARS hardware descriptor-issue FIFO queue specification."""

    queue_scope: str
    queue_depth: int
    lanes: int
    issue_interval_us: float
    first_issue_us: float
    release_policy: str
    evidence_id: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "evidence_id": encode(self.evidence_id),
            "first_issue_us": encode(self.first_issue_us),
            "issue_interval_us": encode(self.issue_interval_us),
            "lanes": encode(self.lanes),
            "queue_depth": encode(self.queue_depth),
            "queue_scope": encode(self.queue_scope),
            "release_policy": encode(self.release_policy),
        }


@dataclass(frozen=True, slots=True)
class ReplayPrefixIdentity:
    cache_key: str = ""
    generation: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_key": encode(self.cache_key),
            "generation": encode(self.generation),
        }


@dataclass(frozen=True, slots=True)
class ReplaySsmBoundary:
    null_block_id: int
    source_state_idx: tuple[Slot[int], ...] = ()
    final_state_idx: Slot[int] = EMPTY_SLOT
    boundary_state_idx: Slot[int] = EMPTY_SLOT
    boundary_tokens: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "null_block_id": encode(self.null_block_id),
            "source_state_idx": encode(self.source_state_idx),
            "final_state_idx": encode(self.final_state_idx),
            "boundary_state_idx": encode(self.boundary_state_idx),
            "boundary_tokens": encode(self.boundary_tokens),
        }


@dataclass(frozen=True, slots=True)
class ReplayRequestView:
    """Sealed request geometry and request-local state used by physical replay."""

    request_id: str
    q_len: int
    context: int
    samples: bool
    phase: ExecutionPhase
    prefix_tokens: int = 0
    priority: int = 0
    padding: bool = False
    semantic_phase: ExecutionPhase | Literal[""] = ""
    execution_mode: str = ""
    media_encoded: bool = False
    draft_verify: bool = True
    draft_prepare: bool = True
    draft_proposal_tokens: int = 0
    draft_accepted_tokens: int = 0
    # Integer commits sampled or allocated by the acceptance policy.
    draft_advanced_tokens: int = 0
    prompt_tokens: int = 0
    global_q_len: int = 0
    query_ranges: tuple[tuple[int, int], ...] = ()
    #: Physical prefix-pool identity of the request's immutable prefix.
    prefix_identity: ReplayPrefixIdentity = ReplayPrefixIdentity()
    #: Optional outer physical tensor padding lengths for rectangular BSND/BNSD/BSH layouts.
    padded_q_len: int = 0
    padded_seq_len: int = 0
    #: Monotonic per-request recurrent/KV state version, slot & prior publication.
    state_version: int = 0
    state_slot: Slot[int] = EMPTY_SLOT
    state_generation: int = 0
    previous_state_publication: str = ""
    #: Next-step speculative proposal width decoupled from the current verified width.
    next_draft_proposal_tokens: Slot[int] = EMPTY_SLOT
    #: Optional typed Mamba/SSM block table row & boundary descriptor for align-mode RecoverSSM.
    mamba_block_table: tuple[int, ...] = field(default_factory=tuple)
    recover_ssm_boundary: Slot[ReplaySsmBoundary] = EMPTY_SLOT
    draft_acceptance_resolved: bool = False

    @property
    def logical_q_len(self) -> int:
        return 0 if self.padding else self.q_len

    @property
    def verify_query_len(self) -> int:
        """Count target query rows including speculative proposals exactly once."""
        q_len = int(self.q_len or 0)
        if self.padding:
            return q_len
        proposals = int(self.draft_proposal_tokens or 0)
        if self.phase == "decode" and proposals > 0:
            return 1 + proposals
        return q_len + proposals

    @property
    def kv_len(self) -> int:
        if self.padding:
            return 0
        return self.context + (self.global_q_len or self.q_len)

    @property
    def physical_q_len(self) -> int:
        """Outer physical query stride (``padded_q_len`` for BSND/BNSD/BSH, else ``q_len``)."""
        return max(int(self.q_len), int(self.padded_q_len))

    @property
    def physical_kv_len(self) -> int:
        """Outer physical KV stride (``padded_seq_len`` for BSND/BNSD/BSH, else ``kv_len``)."""
        return max(int(self.kv_len), int(self.padded_seq_len))

    @property
    def prefix_cache_key(self) -> str:
        return self.prefix_identity.cache_key

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        payload: JsonObject = {
            "context": encode(self.context),
            "draft_acceptance_resolved": encode(self.draft_acceptance_resolved),
            "draft_accepted_tokens": encode(self.draft_accepted_tokens),
            "draft_advanced_tokens": encode(self.draft_advanced_tokens),
            "draft_prepare": encode(self.draft_prepare),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "draft_verify": encode(self.draft_verify),
            "execution_mode": encode(self.execution_mode),
            "global_q_len": encode(self.global_q_len),
            "mamba_block_table": encode(self.mamba_block_table),
            "media_encoded": encode(self.media_encoded),
            "next_draft_proposal_tokens": encode(self.next_draft_proposal_tokens),
            "padded_q_len": encode(self.padded_q_len),
            "padded_seq_len": encode(self.padded_seq_len),
            "padding": encode(self.padding),
            "phase": encode(self.phase),
            "prefix_identity": encode(self.prefix_identity),
            "prefix_tokens": encode(self.prefix_tokens),
            "previous_state_publication": encode(self.previous_state_publication),
            "priority": encode(self.priority),
            "prompt_tokens": encode(self.prompt_tokens),
            "q_len": encode(self.q_len),
            "query_ranges": encode(self.query_ranges),
            "recover_ssm_boundary": encode(self.recover_ssm_boundary),
            "request_id": encode(self.request_id),
            "samples": encode(self.samples),
            "semantic_phase": encode(self.semantic_phase),
            "state_generation": encode(self.state_generation),
            "state_slot": encode(self.state_slot),
            "state_version": encode(self.state_version),
        }
        return payload


@dataclass(frozen=True, slots=True)
class HcclCommGroup:
    group_id: str
    ranks: tuple[int, ...]
    transport: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"]
    comm_quant_mode: int | Literal["default"] = "default"
    fabric_tier: FabricTier | Literal["infer"] = "infer"
    link_semantics: LinkSemantics = "per_port"
    effective_rank_peak_gbps: float = 0.0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "comm_quant_mode": encode(self.comm_quant_mode),
            "effective_rank_peak_gbps": encode(self.effective_rank_peak_gbps),
            "fabric_tier": encode(self.fabric_tier),
            "group_id": encode(self.group_id),
            "link_semantics": encode(self.link_semantics),
            "ranks": encode(self.ranks),
            "transport": encode(self.transport),
        }


PhysicalStorageFormat = StorageFormat | Literal["strided", "PA_NZ_SCALE", "packed_row"]
_PHYSICAL_STORAGE_FORMATS: tuple[PhysicalStorageFormat, ...] = (
    *get_args(StorageFormat),
    "strided",
    "PA_NZ_SCALE",
    "packed_row",
)
_PHYSICAL_STORAGE_FORMAT_BY_TOKEN: Mapping[str, PhysicalStorageFormat] = MappingProxyType({
    member: member for member in _PHYSICAL_STORAGE_FORMATS
})
_PHYSICAL_STORAGE_FORMAT_LOWER: Mapping[str, PhysicalStorageFormat] = MappingProxyType({
    **{member.lower(): member for member in _PHYSICAL_STORAGE_FORMATS},
    "contiguous": "ND",
    "dense": "ND",
    "flat": "ND",
    "tn": "ND",
    "row_major": "ND",
    "rowmajor": "ND",
    "column_major": "ND",
    "col_major": "ND",
    "columnmajor": "ND",
    "pa_nd": "ND",
    "bsh": "ND",
    "sbh": "ND",
    "bhsd": "ND",
    "nchw": "ND",
    "nhwc": "ND",
    "ncdhw": "ND",
    "ndcwh": "ND",
    "ncdwh": "ND",
    "ndhwc": "ND",
    "ncl": "ND",
    "k_only": "ND",
    "expert_grouped": "ND",
    "view": "strided",
    "fractal": "FRACTAL_NZ",
    "fractal_zn": "FRACTAL_NZ",
    "nbsd": "BNSD",
    "bnsd_bsnd": "BSND",
    "bsnd_bnsd": "BNSD",
    "paged": "PA_BSND",
    "paged_kv": "PA_BSND",
    "tnd/pa_bbnd": "TND",
    "packed_k_plus_scale_suffix": "PACKED_LATENT",
    "packed_int8_bf16_rope_fp32_scale": "PACKED_LATENT",
})


def parse_physical_storage_format(raw: str) -> PhysicalStorageFormat:
    """Parse a physical tensor storage layout token into ``PhysicalStorageFormat`` (fail-closed)."""
    if not isinstance(raw, str):
        raise ModelingError(f"invalid_physical_storage_format:{raw!r}")
    token = raw.strip()
    if token in _PHYSICAL_STORAGE_FORMAT_BY_TOKEN:
        return _PHYSICAL_STORAGE_FORMAT_BY_TOKEN[token]
    lowered = token.lower()
    if lowered in _PHYSICAL_STORAGE_FORMAT_LOWER:
        return _PHYSICAL_STORAGE_FORMAT_LOWER[lowered]
    raise ModelingError(f"invalid_physical_storage_format:{raw!r}")


@dataclass(frozen=True, slots=True)
class PhysicalTensorLayout:
    name: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    storage_format: PhysicalStorageFormat
    dtype: DTypeCode
    payload_bytes: int
    physical_bytes: int
    scale_bytes: int = 0
    affine_view: Slot[BitAffineLayout] = EMPTY_SLOT
    affine_version: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if type(self.storage_format) is not str or self.storage_format not in _PHYSICAL_STORAGE_FORMAT_BY_TOKEN:
            raise ModelingError(f"invalid_physical_storage_format:{self.storage_format!r}")
        _require_dtype_code(self.dtype, "physical_tensor_layout_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "logical_shape": encode(self.logical_shape),
            "name": encode(self.name),
            "payload_bytes": encode(self.payload_bytes),
            "physical_bytes": encode(self.physical_bytes),
            "physical_shape": encode(self.physical_shape),
            "scale_bytes": encode(self.scale_bytes),
            "storage_format": encode(self.storage_format),
            "affine_view": encode(self.affine_view),
            "affine_version": encode(self.affine_version),
        }


_E8M0_DTYPES = frozenset({"fp8_e8m0", "e8m0", "ue8m0"})
_FOUR_BIT_PAYLOAD_DTYPES = frozenset({"fp4", "fp4_e2m1", "int4", "mxfp4", "mxfp4_e2m1", "mx_fp4"})
_STANDALONE_SCALE_PORTS = frozenset({
    "weight_scale", "weight_scales", "activation_scale", "activation_scales", "scale", "index_scales",
    "pertoken_scale", "per_token_scale", "mx_scale", "scale_b", "x2_scale", "antiquant_scale",
})
_MX_SCALE_GROUP = 32
_MX_SCALE_PACK = 2
_EMPTY_SHAPE: tuple[()] = ()


def tensor_port_scale_demand(
    port: TensorPortContract, *, box: tuple[tuple[int, int], ...] = (),
    full_shape: tuple[int, ...] = _EMPTY_SHAPE,
) -> Slot[SubgraphScaleDemand]:
    """Size a bound operand's scale plane from its format and address box."""
    dtype = port.scale_dtype.strip().lower()
    shape = port.logical_shape
    group = port.scale_group_size
    scale_shape = port.scale_shape
    if dtype in {"", "none"} or not shape or min(shape) <= 0:
        return EMPTY_SLOT
    has_scale_shape = bool(scale_shape) and min(scale_shape) > 0
    mx = dtype in _E8M0_DTYPES
    if not mx and not has_scale_shape and group <= 0:
        return EMPTY_SLOT
    bits = 8 if mx else int(dtype_bytes(dtype) * 8)
    if mx and has_scale_shape and port.scales.packing == "block2d":
        size = prod(scale_shape)
        return Slot.of(SubgraphScaleDemand(port.port_name, dtype, "global_pre_shard", size, size, group, 2))
    if mx or (group and not has_scale_shape):
        group = group or 32
        payload_bits = 4 if port.dtype.lower() in _FOUR_BIT_PAYLOAD_DTYPES else 8
        fmt = QuantFormatSpec(
            f"MXFP{payload_bits}" if mx else dtype, payload_bits, 8,
            scale_dtype=parse_dtype_code(dtype), scale_elem_bits=bits,
            group_shape=(1, group), scale_domain="global_pre_shard" if mx or box else "shard_local_requant",
            scale_pack_multiple=2 if mx else 1,
        )
        bounds = box or tuple((0, extent) for extent in shape)
        _, physical, _ = fmt.physical_bytes_for_box(bounds, full_shape=full_shape or shape)
        unpacked = replace(fmt, scale_pack_multiple=1)
        _, logical, _ = unpacked.physical_bytes_for_box(bounds, full_shape=full_shape or shape)
        if has_scale_shape and not box:
            physical = max(physical, (prod(scale_shape) * bits + 7) // 8)
        return Slot.of(SubgraphScaleDemand(
            port.port_name, fmt.format_id, fmt.scale_domain, logical, physical, group, fmt.scale_pack_multiple,
        ))
    size = (prod(scale_shape) * bits + 7) // 8
    return Slot.of(SubgraphScaleDemand(port.port_name, dtype, "shard_local_requant", size, size, group))


def invocation_tensor_scale_demand(
    spec: LeafKernelSpec, port: TensorPortContract, *, box: tuple[tuple[int, int], ...],
    full_shape: tuple[int, ...],
) -> Slot[SubgraphScaleDemand]:
    demand = tensor_port_scale_demand(port, box=box, full_shape=full_shape)
    if not (demand.present and port.port_name == "weight" and len(port.scale_shape) >= 2
            and len(port.logical_shape) == 3 and not port.scales.expert_banks
            and isinstance(spec, MatrixKernelSpec) and spec.grouped.present):
        return demand
    grouped = spec.grouped.value
    rows = grouped.group_rows
    if not rows and grouped.routing.present:
        rows = grouped.routing.value.per_expert_token_counts
    if len(rows) != port.scale_shape[0]:
        return demand
    plane = demand.value
    logical, logical_tail = divmod(plane.required_logical_scale_bytes, len(rows))
    physical, physical_tail = divmod(plane.required_physical_scale_bytes, len(rows))
    if logical_tail or physical_tail:
        raise ModelingError("grouped_weight_scale_banks_not_uniform")
    active = sum(count > 0 for count in rows)
    return Slot.of(replace(
        plane, required_logical_scale_bytes=active * logical, required_physical_scale_bytes=active * physical,
        address_runs=active_group_scale_runs(rows, active * physical),
    ))


def implicit_weight_scale_demand(
    kernel: PhysicalKernelOp, weight: TensorPortContract, *,
    box: tuple[tuple[int, int], ...] = (), full_shape: tuple[int, ...] = _EMPTY_SHAPE,
) -> Slot[SubgraphScaleDemand]:
    """Size scale banks read by the matrix ABI when the weight carries no bound plane."""
    spec = kernel.spec
    if (not isinstance(spec, MatrixKernelSpec) or weight.port_name != "weight"
            or not matrix_geometry_flops(spec)
            or weight.scale_dtype.strip().lower() not in {"", "none"}
            or any(port.port_name in {"weight_scale", "weight_scales", "scale_b", "x2_scale", "scale"}
                   for port in kernel.input_ports)):
        return EMPTY_SLOT
    scale_dtype = spec.weight_scale_format.lower()
    if (spec.grouped.present and spec.dtype_b == "int8" and len(weight.logical_shape) == 3
            and scale_dtype in {"bf16", "fp16", "fp32"}):
        grouped = spec.grouped.value
        rows = grouped.group_rows or (
            grouped.routing.value.per_expert_token_counts if grouped.routing.present else ()
        )
        banks = sum(count > 0 for count in rows) if rows else weight.logical_shape[0]
        size = ceil(banks * spec.n * dtype_bytes(scale_dtype))
        return Slot.of(SubgraphScaleDemand(
            "weight", scale_dtype, "shard_local_requant", size, size, spec.k,
            address_runs=active_group_scale_runs(rows, size),
        )) if size else EMPTY_SLOT
    if scale_dtype not in _E8M0_DTYPES:
        return EMPTY_SLOT
    epilogue = spec.mx_quant
    group = epilogue.value.weight_scale_group_size if epilogue.present else 0
    if spec.grouped.present and len(weight.logical_shape) == 3:
        active_banks = sum(row > 0 for row in spec.grouped.value.group_rows)
        if active_banks:
            weight = replace(weight, logical_shape=(active_banks, weight.logical_shape[1], weight.logical_shape[2]))
            box = tuple((0, dim) for dim in weight.logical_shape)
            full_shape = weight.logical_shape
    return tensor_port_scale_demand(
        replace(
            weight,
            scales=replace(weight.scales, dtype=parse_dtype_code(spec.weight_scale_format), group_size=group or 32),
        ),
        box=box, full_shape=full_shape,
    )


def matrix_geometry_flops(spec: LeafKernelSpec) -> int:
    """Compute the matrix work implied by a typed invocation's geometry."""
    if isinstance(spec, MatrixKernelSpec):
        return _gemm_geometry_flops(spec)
    if isinstance(spec, AttentionKernelSpec):
        return _attention_geometry_flops(spec)
    return 0


def _gemm_geometry_flops(spec: MatrixKernelSpec) -> int:
    if spec.variant == "dequant_swiglu_quant":
        return 0
    rows = sum(spec.grouped.value.group_rows) if spec.grouped.present and spec.grouped.value.group_rows else spec.m
    return 2 * rows * spec.n * spec.k if min(rows, spec.n, spec.k) > 0 else 0


def _attention_geometry_flops(spec: AttentionKernelSpec) -> int:
    if (local_flops := local_paged_mla_flops(spec)) is not None:
        return local_flops
    rows = sum(query for query, kv in spec.sequences if kv > 0) if spec.sequences else spec.query_tokens
    if spec.variant == "mla_prolog":
        if spec.prolog.present:
            prolog = spec.prolog.value
            reduction = prolog.q_lora_rank + prolog.kv_lora_rank + prolog.qk_rope_head_dim
            if min(rows, prolog.hidden_size, reduction) > 0:
                return 2 * rows * prolog.hidden_size * reduction
        return 0
    return 2 * rows * spec.num_q_heads * spec.head_dim if min(rows, spec.num_q_heads, spec.head_dim) > 0 else 0


def local_paged_mla_flops(spec: AttentionKernelSpec) -> int | None:
    """Count logical QK and PV work over the absorbed MLA rank's local KV rows."""
    if (spec.variant != "paged_mla" or not spec.cp.present or spec.cp.value.dcp_degree <= 1
            or not spec.mla.present or not spec.mla.value.absorbed or not spec.paged.present):
        return None
    mla, paged = spec.mla.value, spec.paged.value
    selected = paged.selected_tokens
    sequences = spec.sequences or ((spec.query_tokens, selected.value_or(0)),)
    pairs = query_index = 0
    for queries, keys in sequences:
        for offset in range(queries):
            visible = max(0, keys - queries + offset + 1) if spec.causal and spec.sequences else keys
            selections = paged.selection_lists[query_index] if paged.selection_lists else ()
            if paged.selection_lists:
                visible = len(selections)
            window = spec.window_size if not paged.cmp_bank_tokens else 0
            count = min(visible, selected.value_or(visible), window or visible)
            pairs += sum(address >= 0 for address in selections[:count]) if selections else count
            query_index += 1
    return 2 * pairs * spec.num_q_heads * (mla.kv_lora_rank + mla.qk_rope_head_dim + mla.kv_lora_rank)


@dataclass(frozen=True, slots=True)
class FloatingTransposePrecision:
    activation: PrecisionTransition
    weight: PrecisionTransition
    bypassed_conversion: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation": encode(self.activation), "weight": encode(self.weight),
            "bypassed_conversion": encode(self.bypassed_conversion),
        }


@dataclass(frozen=True, slots=True)
class OutputAddressRunBinding:
    port: PortName
    runs: tuple[RegionAddressRun, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"port": encode(self.port), "runs": encode(self.runs)}


def affine_output_runs(layout: BitAffineLayout) -> tuple[RegionAddressRun, ...]:
    return tuple(RegionAddressRun(*run) for run in layout.byte_runs(1))


@dataclass(frozen=True, slots=True)
class PhysicalKernelOp:
    occurrence_key: OccurrenceKey
    source_logical_ids: tuple[str, ...]
    family: KernelFamily
    abi_binding: ResolvedAbiCapability
    inputs: tuple[PhysicalTensorLayout, ...]
    outputs: tuple[PhysicalTensorLayout, ...]
    spec: LeafKernelSpec
    workspace_bytes: int
    hccl_group: Slot[HcclCommGroup]
    stream_id: int
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
    data_deps: tuple[str, ...]
    control_deps: tuple[str, ...]
    input_ports: tuple[TensorPortContract, ...] = ()
    output_ports: tuple[TensorPortContract, ...] = ()
    stream_overlap: Slot[StreamOverlapContract] = field(default_factory=Slot.empty)
    declared_work: ResourceWorkTerms = field(default_factory=ResourceWorkTerms)
    feature_lineage_ids: tuple[str, ...] = ()
    capture_eligibility: Slot[CaptureEligibility] = field(default_factory=Slot.empty)
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    logical_attrs: LogicalOpAttributes = EMPTY_LOGICAL_OP_ATTRIBUTES
    implicit_weight_scale_bytes: int = 0
    fused_expert_geometry: Slot[FusedExpertTransportGeometry] = EMPTY_SLOT
    fused_expert_compute_dtypes: tuple[DTypeCode | Literal[""], DTypeCode | Literal[""]] = ("", "")
    matrix_epilogue_ops_per_element: float = 0
    output_address_runs: tuple[OutputAddressRunBinding, ...] = ()
    region_members: tuple[PhysicalKernelOp, ...] = ()
    floating_transpose_precision: Slot[FloatingTransposePrecision] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if (
            type(self.fused_expert_compute_dtypes) is not tuple
            or len(self.fused_expert_compute_dtypes) != 2
        ):
            raise ModelingError(
                f"fused_expert_compute_dtypes_requires_pair:{self.fused_expert_compute_dtypes!r}"
            )
        for item in self.fused_expert_compute_dtypes:
            _require_optional_dtype_code(item, "fused_expert_compute_dtypes")

    def validate_executable_abi(self, *, allow_ideal: bool = False) -> ResolvedAbiCapability:
        """Require a concrete ABI before passing this op to typed replay."""
        return validate_executable_abi(self.abi_binding, allow_ideal=allow_ideal)

    @property
    def subgraph_source_key(self) -> OccurrenceKey:
        replica, stage, die, op_id = self.occurrence_key
        source_id = self.source_logical_ids[-1] if self.source_logical_ids else op_id
        return replica, stage, die, source_id

    def validate_subgraph_declarations(self, *, required_aic: int = 0, required_aiv: int = 0) -> None:
        aic, aiv = self.declared_work.total_aic_flops, self.declared_work.total_aiv_ops
        if (required_aic or matrix_geometry_flops(self.spec)) and (not isfinite(aic) or aic <= 0):
            raise ModelingError(f"subgraph_conservation_violation:zero_declared_aic_flops:{self.occurrence_key}")
        if required_aiv and (not isfinite(aiv) or aiv <= 0):
            raise ModelingError(f"subgraph_conservation_violation:zero_declared_aiv_ops:{self.occurrence_key}")
        for port in (*self.input_ports, *self.output_ports):
            demand = tensor_port_scale_demand(port)
            if demand.present and port.scale_bytes < demand.value.required_physical_scale_bytes:
                raise ModelingError(
                    f"subgraph_conservation_violation:zero_or_underdeclared_scale_bytes:"
                    f"{self.occurrence_key}:{port.port_name}"
                )

    @property
    def kernel_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_binding": encode(self.abi_binding),
            "capture_eligibility": encode(self.capture_eligibility),
            "capture_mode": encode(self.capture_mode),
            "control_deps": encode(self.control_deps),
            "data_deps": encode(self.data_deps),
            "declared_work": encode(self.declared_work),
            "family": encode(self.family),
            "feature_lineage_ids": encode(self.feature_lineage_ids),
            "output_address_runs": encode(self.output_address_runs),
            "region_members": encode(tuple(member.kernel_sha256 for member in self.region_members)),
            "floating_transpose_precision": encode(self.floating_transpose_precision),
            "hccl_group": encode(self.hccl_group),
            "input_ports": encode(self.input_ports),
            "inputs": encode(self.inputs),
            "occurrence_key": encode(self.occurrence_key),
            "output_ports": encode(self.output_ports),
            "outputs": encode(self.outputs),
            "source_logical_ids": encode(self.source_logical_ids),
            "spec": encode(self.spec),
            "stream_id": encode(self.stream_id),
            "stream_overlap": encode(self.stream_overlap),
            "workspace_bytes": encode(self.workspace_bytes),
            "semantics": encode(self.semantics),
            "logical_attrs": encode(self.logical_attrs),
            "implicit_weight_scale_bytes": encode(self.implicit_weight_scale_bytes),
            "fused_expert_geometry": encode(self.fused_expert_geometry),
            "fused_expert_compute_dtypes": encode(self.fused_expert_compute_dtypes),
            "matrix_epilogue_ops_per_element": encode(self.matrix_epilogue_ops_per_element),
        }


def _work_dtype(dtype: str | DTypeCode) -> DTypeCode:
    parsed = parse_dtype_code(dtype)
    if parsed in _WORK_DTYPES:
        return _WORK_DTYPES[parsed]
    return parsed


class _KernelWorkBudget:
    def __init__(self) -> None:
        self.work: defaultdict[tuple[SemanticWorkKind, DTypeCode], int] = defaultdict(int)
        self.transitions: set[PrecisionTransition] = set()

    def add(self, kind: SemanticWorkKind, dtype: str, ops: int) -> None:
        if ops > 0 and dtype:
            self.work[kind, _work_dtype(dtype)] += ops

    def vector(self, dtype: str, *, alu: int = 0, reduce: int = 0, sfu: int = 0, sort: int = 0) -> None:
        self.add("vector_alu", dtype, alu)
        self.add("vector_reduce", dtype, reduce)
        self.add("vector_sfu", dtype, sfu)
        self.add("sort_topk", dtype, sort)

    def transition(self, source: str, destination: str) -> None:
        if source and destination and source != destination:
            self.transitions.add(PrecisionTransition(_work_dtype(source), _work_dtype(destination)))


def _attention_budget(kernel: PhysicalKernelOp, spec: AttentionKernelSpec, budget: _KernelWorkBudget) -> None:
    if spec.variant == "mla_prolog":
        if spec.prolog.present:
            prolog = spec.prolog.value
            latent = prolog.dsl_d_width or prolog.kv_lora_rank + prolog.qk_rope_head_dim
            query = prolog.dsl_d_width or prolog.qk_nope_head_dim + prolog.qk_rope_head_dim
            rows = spec.query_tokens
            budget.add("matrix_mac", spec.query_dtype, 2 * rows * (
                prolog.hidden_size * (prolog.q_lora_rank + latent) + prolog.q_lora_rank * spec.num_q_heads * query
            ))
            if not prolog.dsl_d_width:
                budget.add("matrix_mac", "bf16", 2 * rows * spec.num_q_heads * prolog.qk_nope_head_dim * prolog.kv_lora_rank)
            if spec.query_dtype == "int8":
                projected = rows * (prolog.q_lora_rank + latent + spec.num_q_heads * query)
                budget.add("matrix_epilogue", spec.output_dtype, projected * int8_dequant_ops_per_output(spec.output_dtype))
                budget.transition("int32", spec.output_dtype)
            alu, reduce, sfu = prolog_vector_work(spec)
            budget.vector(spec.output_dtype, alu=alu, reduce=reduce, sfu=sfu)
            budget.transition(spec.output_dtype, spec.query_dtype)
            budget.transition(spec.output_dtype, spec.kv_dtype)
        return
    pair_geometry = kernel.logical_attrs.attention_local_pairs
    pairs = pair_geometry.value if pair_geometry.present else spec.visible_pairs() or 0
    qk, pv = attention_matrix_work(pairs, spec.num_q_heads, *spec.arithmetic_widths())
    budget.add("attention_qk", spec.query_dtype, qk)
    budget.add("attention_pv", spec.query_dtype, pv)
    budget.vector(spec.query_dtype, reduce=5 * pairs * spec.num_q_heads)


def _moe_budget(kernel: PhysicalKernelOp, spec: MoeDispatchKernelSpec, budget: _KernelWorkBudget) -> None:
    if spec.stage == "mc2_gemm" and kernel.logical_attrs.matrix_geometry.present:
        matrix = kernel.logical_attrs.matrix_geometry.value
        budget.add("matrix_mac", spec.dispatch_dtype, 2 * matrix.m * matrix.n * matrix.k)
        return
    if (spec.stage != "fused_dispatch_ffn_combine" or not kernel.fused_expert_geometry.present
            or kernel.abi_binding.implementation_id.removeprefix(CANN_ENTRY_PREFIX) not in FUSED_MOE_IMPLEMENTATIONS):
        return
    fused = kernel.fused_expert_geometry.value
    activation = kernel.logical_attrs.activation_kind.text_or("")
    ungated = activation in {"gelu", "gelu_tanh"}
    rows, width, intermediate = fused.routed_rows, spec.hidden_size, spec.intermediate_size
    up_cols = intermediate if ungated and spec.fused_mc2_mode == 1 else 2 * intermediate
    down_cols = 2 * intermediate if ungated and spec.fused_mc2_mode != 1 else intermediate
    routed_dtype, shared_dtype = kernel.fused_expert_compute_dtypes
    budget.add("matrix_mac", "int4" if fused.gmm1_msd_w4a8 else routed_dtype,
               round(2 * rows * width * up_cols * (1 + fused.gmm1_msd_w4a8)))
    budget.add("matrix_mac", "int4" if fused.gmm2_msd_w4a8 else routed_dtype,
               round(2 * rows * width * down_cols * (1 + fused.gmm2_msd_w4a8)))
    tokens, shared = round(spec.tokens), fused.shared_intermediate
    shared_down = shared * (2 if ungated else 1)
    budget.add("matrix_mac", shared_dtype, 2 * tokens * width * (2 * shared + shared_down))
    ops_by_activation = {"swigluoai": _CLAMPED_SWIGLU_OPS_PER_ELEMENT, "situglu": 7, "situ": 7}
    activation_ops = _SWIGLU_OPS_PER_ELEMENT
    if activation in ops_by_activation:
        activation_ops = ops_by_activation[activation]
    elif (kernel.semantics.present
          and isinstance(kernel.semantics.value, NormPointwiseSemantics)
          and kernel.semantics.value.activation.clamp_limit.value_or(0.0) > 0.0):
        activation_ops = _CLAMPED_SWIGLU_OPS_PER_ELEMENT
    assignments = tokens * spec.top_k
    int8_dispatch = spec.dispatch_dtype == "int8"
    mx_dispatch = spec.fused_mc2_mode != 1 and not int8_dispatch
    scale_lanes = assignments * ceil(width / _MX_SCALE_GROUP) if mx_dispatch else 0
    quant_group = _MX_SCALE_GROUP if mx_dispatch else width
    quant_alu, quant_reduce = group_quant_work(float(assignments), width, quant_group)
    routing_ops = assignments * (3 * width + 4) + quant_alu + 2 * scale_lanes
    budget.vector(spec.dtype, alu=ceil(
        (rows * down_cols + tokens * shared_down) * (activation_ops + _QUANT_OPS_PER_ELEMENT)
        + routing_ops + tokens * width * bool(shared)
        + 5 * rows * (up_cols * fused.gmm1_msd_w4a8 + width * fused.gmm2_msd_w4a8)
    ), reduce=quant_reduce)
    if int8_dispatch:
        outputs = rows * (up_cols + width) + tokens * (2 * shared + width) * bool(shared)
        budget.add("matrix_epilogue", spec.dtype, round(int8_dequant_ops_per_output(spec.dtype) * outputs))
        budget.transition("int32", spec.dtype)
    budget.transition(spec.dtype, spec.dispatch_dtype if mx_dispatch else "int8")


def _moe_routing_budget(kernel: PhysicalKernelOp, spec: MoeRoutingKernelSpec, budget: _KernelWorkBudget) -> None:
    if spec.variant == "moe_unpermute_finalize":
        weights = next((port for port in kernel.input_ports if port.port_name in {"probs", "weights"}), None)
        tokens, width, top_k = spec.unpermute_shape(kernel.output_ports, weights)
        assignments = tokens * top_k
        casts = assignments * (dtype_bytes(spec.dtype) < 4) + tokens * (dtype_bytes(spec.output_dtype) < 4)
        budget.vector(spec.dtype, alu=(2 * assignments - tokens + casts) * width + assignments)
    elif spec.variant.startswith("moe_gating_"):
        alu, reduction, sfu, sort = spec.gating_arithmetic()
        for dtype in {spec.dtype, spec.output_dtype}:
            budget.vector(dtype, alu=alu, reduce=reduction, sfu=sfu, sort=sort)
    else:
        scores = spec.tokens * spec.num_experts
        for dtype in {spec.dtype, spec.output_dtype, DTypeCode.BF16}:
            budget.vector(dtype, alu=5 * scores,
                          sort=scores * (4 + spec.num_experts.bit_length()) + spec.tokens * spec.top_k)


def _rotary_budget(kernel: PhysicalKernelOp, spec: VectorNormKernelSpec, budget: _KernelWorkBudget) -> None:
    params = spec.rotary.value
    dtype = spec.input_dtype
    recipe = kernel.logical_attrs.source_recipe.value_or("")
    if recipe in {"split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused"}:
        query = next((port for port in kernel.output_ports if port.port_name in {"query", "out_q"}), None)
        key = next((port for port in kernel.output_ports if port.port_name in {"key", "out_k"}), None)
        if query is None or key is None:
            raise ModelingError(f"split_qkv_rotary_missing_output_geometry:{kernel.occurrence_key}")
        tokens = query.logical_shape[0]
        heads = (prod(query.logical_shape[1:]) + prod(key.logical_shape[1:])) // params.head_dim
        gate = next((prod(port.logical_shape) for port in kernel.output_ports if port.port_name in {"gate", "out_gate"}), 0)
        alu, reduction, sfu, casts = split_qkv_rotary_work(
            tokens, heads, params.head_dim, params.rotary_width, gate,
            bias=spec.has_bias, narrow=dtype_bytes(dtype) < dtype_bytes("fp32"),
        )
        budget.vector(dtype, alu=alu + casts, reduce=reduction, sfu=sfu)
        return
    binding = kernel.abi_binding
    selectors = (binding.aclnn_symbol, binding.abi_id, binding.implementation_id)
    rotary_abis = ROTARY_CACHE_ABIS | ROTARY_APPLY_ABIS | {ROTARY_PRECOMPUTE_ABI, ROTARY_SISO_ABI}
    abi = next((name for selector in selectors if (name := selector.removeprefix(CANN_ENTRY_PREFIX)) in rotary_abis), "")
    key_port = next((port for port in kernel.input_ports if port.port_name in ROTARY_KEY_PORTS), None)
    coefficient_dtype = next((port.dtype for port in kernel.input_ports if port.port_name in ROTARY_COEFFICIENT_PORTS),
                             params.coefficient_dtype)
    heads = params.num_heads
    if abi == ROTARY_PRECOMPUTE_ABI:
        tokens, heads = spec.rows, 1
    else:
        tokens = params.token_rows(spec.rows, spec.width, abi)
    kv_heads = rotary_key_head_count(params, tokens, prod(key_port.logical_shape) if key_port is not None else 0, abi)
    alu, sfu = rotary_geometry_work(
        params, tokens, heads, kv_heads, dtype_bytes(dtype), dtype_bytes(spec.output_dtype),
        dtype_bytes(coefficient_dtype), dtype_bytes(spec.compute_dtype), abi,
    )
    budget.vector(dtype, alu=alu, sfu=sfu)


def _vector_budget(kernel: PhysicalKernelOp, spec: VectorNormKernelSpec, budget: _KernelWorkBudget) -> None:
    if spec.affine_transfer.present:
        transfer = spec.affine_transfer.value
        source, target = transfer.source, transfer.destination
        if (not transfer.source_auth.present or transfer.source_auth.value.version != transfer.source_version
                or not check_authorized_bit_region(source, transfer.source_auth.value)
                or kernel.abi_binding.device_kernel_expansion != (transfer.kind,)
                or kernel.abi_binding.aclnn_symbol != transfer.aclnn_symbol
                or len(kernel.inputs) != 1 or len(kernel.outputs) != 1
                or kernel.inputs[0].affine_view != Slot.of(source) or kernel.outputs[0].affine_view != Slot.of(target)
                or kernel.inputs[0].affine_version != Slot.of(transfer.source_version)
                or kernel.outputs[0].affine_version != Slot.of(transfer.destination_version)
                or kernel.declared_work.hbm_read_bytes != source.payload_bytes
                or kernel.declared_work.hbm_write_bytes != target.payload_bytes):
            raise ModelingError(f"post_lowering_work_conservation_violation:affine_transfer:{kernel.occurrence_key}")
        if spec.vector_terms.present:
            _vector_ssa_budget(spec.vector_terms.value, budget)
        elif transfer.kind == "Cast":
            budget.vector(source.dtype, alu=prod(target.shape))
            budget.transition(source.dtype, target.dtype)
        return
    if spec.vector_terms.present:
        _vector_ssa_budget(spec.vector_terms.value, budget)
        return
    dtype, rows, width, variant = spec.input_dtype, spec.rows, spec.width, spec.variant
    elements = rows * width
    recipe = kernel.logical_attrs.source_recipe.value_or("")
    binding = kernel.abi_binding
    operator = (binding.aclnn_symbol or binding.abi_id or binding.implementation_id).removeprefix(CANN_ENTRY_PREFIX)
    if variant == "attention_metadata":
        return
    if spec.compression_pool.present:
        budget.vector(dtype, alu=spec.compression_pool.value.arithmetic())
    elif spec.candidate_merge.present:
        budget.vector(dtype, sort=round(spec.candidate_merge.value.work()[2]))
    elif variant == "topk_sort" and spec.reduction_extent:
        outputs = next((port.logical_shape for port in kernel.output_ports if port.logical_shape), ())
        budget.vector(dtype, sort=sort32_topk_work(prod(outputs[:-1]) if outputs else rows, spec.reduction_extent))
    elif spec.gelu.present:
        alu, sfu = gelu_work(elements, spec.gelu.value)
        budget.vector(dtype, alu=alu, sfu=sfu)
    elif spec.kda_gate_width:
        alu, sfu = kda_gate_work(rows, width, spec.kda_gate_width)
        budget.vector(dtype, alu=alu, sfu=sfu)
    elif recipe == "kda_prepare_commit_plan":
        budget.vector(dtype, alu=elements * KDA_COMMIT_PLAN_OPS_PER_REQUEST)
    elif variant == "gdn_gating":
        alu, sfu, casts = gdn_gate_work(
            elements, spec.decay_input_dtype or dtype, spec.beta_input_dtype or dtype, spec.beta_output_dtype or dtype,
        )
        budget.vector(dtype, alu=alu + casts, sfu=sfu)
    elif variant == "quantize" and spec.active_rows.present:
        alu, reduction = group_quant_work(spec.active_rows.value, width, spec.quant_group_size)
        budget.vector(dtype, alu=alu, reduce=reduction)
    elif spec.pad_geometry.present:
        input_rows, output_rows = spec.pad_geometry.value
        budget.vector(dtype, alu=sequence_right_pad_work(input_rows, output_rows, width))
    elif recipe == "sequence_parallel_aligned_clone":
        return
    elif recipe == "router_group_score_top2" and kernel.input_ports:
        input_shape = kernel.input_ports[0].logical_shape
        budget.vector(dtype, sort=router_topk_work(rows, prod(input_shape[1:]), width, "group_score"))
    elif recipe in {"router_group_topk", "router_expert_topk"} and kernel.input_ports:
        mode: RouterTopkMode = "group_topk" if recipe == "router_group_topk" else "expert_topk"
        budget.vector(dtype, sort=router_topk_work(rows, kernel.input_ports[0].logical_shape[-1], width, mode))
    elif recipe == "select_expert_logits" and kernel.input_ports:
        budget.vector(dtype, sort=router_topk_work(rows, kernel.input_ports[0].logical_shape[-1], width, "expert_topk"))
    elif spec.dcp_lse_merge.present:
        budget.vector(dtype, reduce=spec.dcp_lse_merge.value.arithmetic(rows, width))
    elif recipe in {"candidate_sort_cast", "compress_input_cast"}:
        budget.vector(dtype, alu=elements)
    elif variant == "reduce_sum":
        budget.vector(dtype, reduce=reduction_sum_work(elements, spec.reduction_extent))
    elif variant in {"rmsnorm", SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm", "add_rmsnorm", "add_rmsnorm_quant"}:
        layernorm = variant == "layernorm"
        alu, reduction, sfu = rms_work(
            rows, width, weighted=spec.has_norm_weight, bias=spec.has_bias, layernorm=layernorm,
            residual=spec.has_residual_add or variant in {"add_rmsnorm", "add_rmsnorm_quant"},
            weight_offset=spec.has_norm_weight_offset or variant == SpecializedVectorAbi.UNIT_OFFSET_RMS,
        )
        if variant == "add_rmsnorm_quant":
            active_rows = spec.active_rows.value_or(float(rows))
            quant_alu, quant_reduce = group_quant_work(active_rows, width, spec.quant_group_size)
            alu, reduction = alu + quant_alu, reduction + quant_reduce
        budget.vector(dtype, alu=alu, reduce=reduction, sfu=sfu)
    elif variant == "swiglu_quant" or operator == "SwiGluQuant" or recipe == "swiglu_quantize":
        payload = max((prod(port.logical_shape) for port in kernel.output_ports), default=0)
        budget.vector(dtype, alu=max(elements // 2, payload) * (9 + _QUANT_OPS_PER_ELEMENT) + 8 * rows)
    elif spec.rotary.present:
        _rotary_budget(kernel, spec, budget)
    elif kernel.semantics.present and isinstance(semantics := kernel.semantics.value, NormPointwiseSemantics) and (
        semantics.activation.kind == "clipped_swiglu"
        and (recipe == "clipped_swiglu_sigmoid" or operator == "ClippedSwiglu")
    ):
        activation = semantics.activation
        if recipe == "clipped_swiglu_sigmoid":
            budget.vector(dtype, alu=elements * (1 + (activation.alpha != 1.0)), sfu=elements)
        else:
            budget.vector(dtype, alu=elements * clipped_swiglu_passes(activation.alpha, activation.beta))
    elif spec.variant == "qk_rmsnorm_rotary":
        _, _, statistics = kernel.input_ports
        norm_elements = sum(prod(port.logical_shape) for port in kernel.output_ports)
        rotary_ops_per_element = 6
        weighted_scale_ops_per_element = 2
        inverse_rms_ops_per_statistic = 3
        budget.vector(dtype, alu=(
            rotary_ops_per_element * elements
            + weighted_scale_ops_per_element * norm_elements
            + inverse_rms_ops_per_statistic * prod(statistics.logical_shape)
        ))
    else:
        elements = max(elements, sum(prod(port.logical_shape) for port in kernel.output_ports))
        passes_by_recipe = {
            "swiglu": 9, "swiglu_clamped": 9, "linear_output_norm_gate": 9, "hc_inverse_rms": 3,
        }
        if operator == "DynamicBlockQuantV2" or kernel.family in {"swiglu", "swiglu_clamped"}:
            operations = 9 * elements
        elif recipe in passes_by_recipe:
            operations = passes_by_recipe[recipe] * elements
        else:
            operations = round(kernel.declared_work.total_aiv_ops)
        cast_dtype = spec.output_dtype if recipe == "hc_values_fp32" else dtype
        budget.vector(cast_dtype, alu=operations)
        if recipe == "catalog_engram_gate_apply":
            budget.vector(dtype, alu=5 * elements + 16 * rows)
        if kernel.family in {"softmax", "attention_merge", "dcp_logsumexp_attention_update"}:
            budget.vector(dtype, reduce=5 * elements)
        if kernel.family in {"sigmoid", "gelu", "gelu_tanh", "exp", "tanh"}:
            budget.vector(dtype, sfu=5 * elements)
        if variant == "rejection_sampler":
            vocab = kernel.logical_attrs.vocab_size.value_or(width)
            tiles = ceil(vocab / _REJECTION_VOCAB_TILE)
            kind: SemanticWorkKind = "vector_alu" if kernel.family == "acceptance" else "sort_topk"
            budget.add(kind, dtype, rows * tiles * 10)
        elif variant == "topk_sort":
            budget.vector(dtype, sort=elements * max(1, width.bit_length()))
    if variant in {"quantize", "dequantize", "cast", "swiglu_quant", "add_rmsnorm_quant"}:
        budget.transition(dtype, spec.output_dtype)


def _vector_ssa_budget(program: VectorSemantics, budget: _KernelWorkBudget) -> None:
    for (kind, dtype), amount in vector_semantic_work(program.terms).items():
        budget.add(kind, dtype, amount)
    origins = {name.value: frozenset({port.dtype}) for name, port in program.inputs}
    for term in program.terms:
        ancestry = frozenset(dtype for ref in term.operands if isinstance(ref, str) for dtype in origins[ref])
        if term.conversion.present:
            conversion = term.conversion.value
            for src_dtype in ancestry | {conversion.src_dtype}:
                budget.transition(src_dtype, conversion.dst_dtype)
        origins[term.result] = ancestry | {term.output_dtype}


def vector_semantic_work(terms: tuple[VectorTermBinding, ...]) -> dict[tuple[SemanticWorkKind, DTypeCode], int]:
    budget = _KernelWorkBudget()
    for term in terms:
        amount = term.operations
        if term.pipe_work == "sort" and amount:
            budget.vector(term.dtype, sort=sort32_topk_work(amount // term.reduction_extent, term.reduction_extent))
        elif term.pipe_work == "reduce":
            budget.vector(term.dtype, reduce=amount)
        elif term.pipe_work == "sfu":
            budget.vector(term.dtype, sfu=amount)
        else:
            budget.vector(term.dtype, alu=amount)
    return dict(budget.work)


def _recurrent_budget(kernel: PhysicalKernelOp, spec: RecurrentKernelSpec, budget: _KernelWorkBudget) -> None:
    recipe = kernel.logical_attrs.source_recipe.value_or("")
    if spec.variant == "recover_ssm_commit" and spec.recover_ssm.present:
        budget.vector(spec.dtype, alu=spec.recover_commit_work())
        return
    if kernel.family == "triangular_solve":
        flops, vector_ops = spec.triangular_solve_work()
        budget.add("matrix_mac", spec.dtype, flops)
        budget.vector(spec.dtype, alu=vector_ops)
        return
    if spec.gdn.present and recipe.startswith("chunk_products"):
        flops, vector_ops = spec.gdn_chunk_products_work()
        budget.add("matrix_mac", spec.dtype, flops)
        budget.vector(spec.dtype, alu=vector_ops)
        return
    if spec.kda.present and kernel.abi_binding.implementation_id == "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra":
        budget.vector(spec.dtype, alu=spec.kda_chunk_products_work() + spec.fused_qk_l2norm_ops)
        return
    if spec.gdn.present and recipe == "gdn_state_arch35_chunk32":
        flops, vector_ops = spec.gdn_chunk32_state_work()
        budget.add("matrix_mac", "bf16", flops)
        budget.vector("fp32", alu=vector_ops)
        return
    tokens = sum(spec.lengths)
    if spec.gdn.present or spec.kda.present:
        area = (spec.gdn.value.hv * spec.gdn.value.dk * spec.gdn.value.dv if spec.gdn.present
                else spec.kda.value.heads * spec.kda.value.dk * spec.kda.value.dv) * tokens
        if spec.variant in {"gdn_prefill_chunk32", "gdn_prefill_chunk64", "kda_chunk_prefill"}:
            budget.add("matrix_mac", spec.dtype, 6 * area)
        preprocess = spec.gdn_decode_preprocess_work() if spec.gdn.present else 0
        budget.vector(spec.dtype, alu=12 * area + preprocess, reduce=area, sfu=area)
    if spec.causal_conv.present:
        alu, sfu = spec.causal_conv.value.arithmetic(spec.lengths, spec.cache_indices)
        budget.vector(spec.dtype, alu=alu, sfu=sfu)


HC_PRE_FUSED = "hc_pre_fused"
HC_POST_FUSED = "hc_post_fused"
HC_PRE_SYMBOLS = frozenset({"_C_ascend.hc_pre", "_C_ascend.npu_hc_pre_v2", "hc_pre_sinkhorn", "HcPre", "hc_pre"})
HC_COMBINE = "_hc_combine_kernel"
HC_COMBINE_FINAL = "_hc_combine_final_kernel"
HC_COMBINE_NORM = "_hc_combine_norm_kernel"
HC_INJECTION_LOGIT_OPS = 6
_HC_COLLAPSE_SIGMOID_OPS = 4
_HC_PRE_AFFINE_OPS = 5
_HC_RMS_FINALIZE_OPS = 3
_HC_RMS_ELEMENT_OPS = 3


def hc_pre_arithmetic(spec: HyperConnKernelSpec) -> tuple[int, int, int]:
    params = spec.mhc.value
    rows, hidden, streams = spec.tokens, spec.hidden_size, params.hc_mult
    dot_width = streams * hidden
    mixes = params.n_mix or streams * (streams + 2)
    fp32 = rows * (_HC_RMS_ELEMENT_OPS * dot_width + _HC_RMS_FINALIZE_OPS + _HC_PRE_AFFINE_OPS * mixes)
    fp32 += sum(params.split_sinkhorn_work(rows)) if params.sinkhorn_iters else 0
    return 2 * rows * dot_width * mixes, fp32, rows * hidden * (2 * streams - 1)


def hc_post_arithmetic(rows: int, hidden: int, streams: int) -> int:
    return rows * hidden * streams * (2 * streams + 1)


def text_gated_arithmetic(spec: HyperConnKernelSpec) -> tuple[int, tuple[int, int, int], int, int, int]:
    text = spec.text_gated.value
    rows, hidden, streams = spec.tokens, spec.hidden_size, text.hc_mult
    gates = streams if text.has_gate else 0
    norm = rms_work(rows * streams, hidden, weighted=text.has_gamma, weight_offset=text.has_gamma)
    down = rows * (_SILU_OPS_PER_ELEMENT * text.rank + HC_INJECTION_LOGIT_OPS * gates)
    mixed = hyper_connection_gate_mix_work(rows, hidden, streams)
    return 2 * rows * text.d_dim * (2 * text.rank + gates), norm, down, mixed, gates


def hc_combine_arithmetic(rows: int, hidden: int, streams: int, has_injection: bool) -> int:
    return rows * hidden * streams * (1 + has_injection)


def _hyper_connection_budget(kernel: PhysicalKernelOp, spec: HyperConnKernelSpec, budget: _KernelWorkBudget) -> None:
    rows, hidden, dtype = spec.tokens, spec.hidden_size, spec.dtype
    implementation = kernel.abi_binding.implementation_id
    recipe = kernel.logical_attrs.source_recipe.value_or("")
    if spec.text_gated.present:
        matrix, (alu, reduce, sfu), down, mixed, _ = text_gated_arithmetic(spec)
        budget.add("matrix_mac", dtype, matrix)
        budget.vector(dtype, alu=alu + down + mixed, reduce=reduce, sfu=sfu)
    elif spec.mhc.present:
        params = spec.mhc.value
        streams = params.hc_mult
        if spec.variant == "mhc_fused_native" and implementation in HC_PRE_SYMBOLS:
            matrix, fp32, mixed = hc_pre_arithmetic(spec)
            budget.add("matrix_mac", "fp32", matrix)
            budget.vector("fp32", alu=fp32)
            budget.vector(dtype, alu=mixed)
            budget.transition(dtype, "fp32")
        elif spec.variant == "mhc_sinkhorn":
            budget.vector(dtype, alu=sum(params.split_sinkhorn_work(rows)) if params.sinkhorn_iters else 0)
        elif implementation == "_hc_gate_mix_kernel":
            if kernel.inputs and hidden:
                streams = kernel.inputs[0].logical_shape[-1] // hidden
                budget.vector(dtype, alu=hyper_connection_gate_mix_work(rows, hidden, streams))
        elif recipe == "hc_final_collapse_sigmoid":
            budget.vector(dtype, alu=_HC_COLLAPSE_SIGMOID_OPS * rows * hidden)
        elif recipe == "hc_final_collapse_mix" and not any(port.port_name == "injection" for port in kernel.input_ports):
            budget.vector(dtype, alu=2 * rows * hidden * streams)
        elif implementation in {HC_COMBINE, HC_COMBINE_FINAL, HC_COMBINE_NORM} and recipe != "hc_pre_mix":
            has_injection = any(port.port_name == "injection" for port in kernel.input_ports)
            budget.vector(dtype, alu=hc_combine_arithmetic(rows, hidden, streams, has_injection))
            if implementation == HC_COMBINE_NORM:
                alu, reduction, sfu = rms_work(rows * streams, hidden, weight_offset=True)
                budget.vector(dtype, alu=alu, reduce=reduction, sfu=sfu)
        elif spec.variant == "mhc_pre_mix":
            budget.vector(dtype, alu=rows * hidden * (2 * streams - 1))
        else:
            budget.vector(dtype, alu=hc_post_arithmetic(rows, hidden, streams))
            if params.has_collapse:
                budget.vector(dtype, alu=rows * (hidden * (2 * streams + 3) + 2))
    elif spec.engram_gate.present:
        engram = spec.engram_gate.value
        budget.vector(dtype, alu=engram.active_tokens * (10 * hidden + 21))
    elif spec.attn_res.present:
        budget.vector(dtype, alu=sum(spec.attn_res.value.arithmetic(rows, hidden)))


def is_shared_dequant_swiglu(matrix: Slot[MatrixExecutionDeclaration]) -> bool:
    return (matrix.present and matrix.value.variant.value_or("dense_gemm") == "dequant_swiglu_quant"
            and not matrix.value.grouped.present)


def shared_dequant_swiglu_work(rows: int, width: int) -> tuple[int, int, int]:
    """Count FP32 ALU, row-max comparisons and exponentials.

    Each accumulator element needs one cast and two scale multiplies.
    Requantization applies abs, a rescale and an INT8 conversion per result
    and computes one scale per row.
    """
    elements = rows * width
    dequant_alu = 2 * elements * 3
    swiglu_alu = elements * (_SWIGLU_OPS_PER_ELEMENT - 1)
    quant_alu = 3 * elements + rows
    return dequant_alu + swiglu_alu + quant_alu, rows * max(0, width - 1), elements


def _kernel_work_budget(kernel: PhysicalKernelOp) -> _KernelWorkBudget:
    spec = kernel.spec
    budget = _KernelWorkBudget()
    if kernel.region_members:
        for member in kernel.region_members:
            local = _kernel_work_budget(member)
            for key, amount in local.work.items():
                budget.work[key] += amount
            budget.transitions.update(local.transitions)
        return budget
    if spec.kind == "matrix":
        if (spec.variant == "dequant_swiglu_quant" and spec.k == 0
                and kernel.abi_binding.aclnn_symbol == cann_symbols.DequantSwigluQuant):
            alu, reduction, sfu = shared_dequant_swiglu_work(spec.m, spec.n // 2)
            budget.vector("fp32", alu=alu, reduce=reduction, sfu=sfu)
            budget.transition(spec.dtype_a, "fp32")
            budget.transition("fp32", spec.output_dtype)
            return budget
        budget.add("matrix_mac", spec.compute_dtype, _gemm_geometry_flops(spec))
        elements = spec.m * spec.n
        epilogue_ops = round(elements * kernel.matrix_epilogue_ops_per_element)
        accumulator = "fp32"
        if spec.compute_dtype in {"int8", "int4"}:
            accumulator = "int32"
        budget.transition(accumulator, spec.output_dtype)
        if kernel.semantics.present and isinstance(vector_program := kernel.semantics.value, VectorSemantics):
            _vector_ssa_budget(vector_program, budget)
        elif spec.variant == "dequant_swiglu_quant" or (
            spec.variant == "grouped_swiglu_quant"
            and kernel.abi_binding.aclnn_symbol in _GROUPED_SWIGLU_EPILOGUE_ABIS
        ):
            payload_width = spec.n // 2
            mx_output = spec.mx_quant.present and spec.mx_quant.value.epilogue_scale_plane == "e8m0_block1x32"
            group = _MX_SCALE_GROUP if mx_output else 0
            quant_alu, quant_reduce = group_quant_work(float(spec.m), payload_width, group)
            pointwise = kernel.semantics.value if kernel.semantics.present else None
            activation = pointwise.activation if isinstance(pointwise, NormPointwiseSemantics) else None
            passes = (clipped_swiglu_passes(activation.alpha, activation.beta)
                      if activation is not None and activation.kind == "clipped_swiglu"
                      else _SWIGLU_OPS_PER_ELEMENT)
            budget.vector("bf16", alu=passes * spec.m * payload_width + quant_alu, reduce=quant_reduce)
            budget.add("matrix_epilogue", "bf16", epilogue_ops)
            budget.transition(accumulator, "bf16")
            budget.transition("bf16", spec.output_dtype)
        else:
            budget.add("matrix_epilogue", spec.output_dtype, epilogue_ops)
        budget.vector(spec.dtype_a, alu=epilogue_ops)
    elif spec.kind == "attention":
        _attention_budget(kernel, spec, budget)
    elif spec.kind == "sparse_indexer":
        if spec.pool_indexer.present:
            qk, reduction, sort, publication = spec.pool_indexer.value.arithmetic(spec.index_heads, spec.index_dim)
            budget.add("attention_qk", spec.query_dtype, qk)
            budget.vector(spec.query_dtype, reduce=reduction, sort=sort)
            budget.vector(spec.output_dtype, alu=publication)
            return budget
        if spec.variant == "dsa_indexer_prolog" and kernel.abi_binding.abi_id == "KeyPool":
            budget.add("matrix_mac", spec.query_dtype, 4 * spec.query_tokens * spec.scanned_rows * spec.index_dim)
            budget.vector(spec.query_dtype, alu=16 * spec.query_tokens * spec.index_dim * spec.compress_ratio)
            return budget
        pairs = spec.visible_pairs()
        budget.add("attention_qk", spec.query_dtype, 2 * pairs * spec.index_heads * spec.index_dim)
        if spec.quant_v2_reduction.present:
            cube, vector = spec.quant_v2_reduction.value.arithmetic(pairs, spec.index_heads)
            budget.add("attention_qk", spec.head_weight_dtype, cube)
            budget.vector(spec.query_dtype, sort=round(vector))
            return budget
        binding = kernel.abi_binding
        operator = (binding.aclnn_symbol or binding.abi_id or binding.implementation_id).removeprefix(CANN_ENTRY_PREFIX)
        recipe = kernel.logical_attrs.source_recipe.value_or("")
        sort_dtype = spec.output_dtype if operator == "LightningIndexer" and recipe != "index_scores" else spec.query_dtype
        if spec.selection_scan_rows.present:
            budget.vector(sort_dtype, sort=index_score_selection_work(
                spec.scanned_rows, spec.index_heads, spec.selection_scan_rows.value,
            ))
        else:
            budget.vector(sort_dtype, sort=pairs * spec.index_heads * 3
                          + spec.query_tokens * spec.topk_items * spec.topk_items.bit_length())
    elif spec.kind == "moe_dispatch":
        _moe_budget(kernel, spec, budget)
    elif spec.kind == "moe_routing":
        _moe_routing_budget(kernel, spec, budget)
    elif spec.kind == "vector_norm":
        _vector_budget(kernel, spec, budget)
    elif spec.kind == "cache_commit":
        if (spec.state_plane == "index_k" and spec.index_write_kind == "scatter"
                and kernel.logical_attrs.kv_plane_count == Slot.of(1)):
            roles = {port.port_name: port for port in kernel.input_ports}
            slots = roles.get("slot_mapping")
            payload_bytes = spec.tokens * spec.row_bytes
            if (not spec.tokens or spec.source_dtype != spec.cache_dtype or spec.slot_count != spec.tokens
                    or slots is None or slots.logical_shape != (spec.tokens,)
                    or slots.dtype not in {"int32", "int64"}
                    or kernel.declared_work.hbm_read_bytes != payload_bytes + slots.payload_bytes
                    or kernel.declared_work.hbm_write_bytes != payload_bytes):
                raise ModelingError(f"post_lowering_work_conservation_violation:index_cache_scatter:{kernel.occurrence_key}")
            return budget
        if spec.variant == "index_cache_writer" and spec.index_payload_width:
            budget.vector(spec.source_dtype, alu=spec.index_write_work())
            if spec.index_write_kind != "scatter":
                budget.transition(spec.source_dtype, spec.cache_dtype)
            return budget
        if spec.cache_quant_group_size:
            budget.vector(spec.source_dtype, alu=spec.conversion_work())
            budget.transition(spec.source_dtype, spec.cache_dtype)
            return budget
        elements = max(round(spec.tokens * spec.row_bytes / dtype_bytes(spec.cache_dtype)),
                       sum(prod(port.logical_shape) for port in kernel.input_ports if not port.producer_op_id.startswith("r")))
        budget.vector(spec.source_dtype, alu=elements * (_QUANT_OPS_PER_ELEMENT ** 2))
        budget.transition(spec.source_dtype, spec.cache_dtype)
    elif spec.kind == "recurrent":
        _recurrent_budget(kernel, spec, budget)
    elif spec.kind == "hyper_conn":
        _hyper_connection_budget(kernel, spec, budget)
    elif spec.kind == "diffusion":
        if spec.sparse_attn.present:
            attn = spec.sparse_attn.value
            dense_pairs = attn.q_seq_len * attn.kv_seq_len
            pairs = attn.batch_size * attn.num_heads * min(
                dense_pairs, attn.active_block_count * attn.block_q * attn.block_k if attn.active_block_count else dense_pairs,
            )
            budget.add("attention_qk", attn.q_dtype, 2 * pairs * attn.head_dim)
            budget.add("attention_pv", attn.q_dtype, 2 * pairs * attn.head_dim)
            budget.vector(attn.q_dtype, reduce=5 * pairs)
        elif spec.block.present:
            block = spec.block.value
            elements = block.tokens * block.hidden_size
            budget.add("matrix_mac", spec.dtype, elements * (
                4 * block.laurel_rank if spec.variant == "laurel" else 6 * block.intermediate_size
            ))
            budget.vector(spec.dtype, alu=8 * elements + 5 * block.tokens * block.intermediate_size, reduce=elements)
        elif spec.norm_rope.present:
            norm = spec.norm_rope.value
            alu, reduction, sfu, rotation = norm.arithmetic()
            budget.vector(spec.dtype, alu=alu + rotation, reduce=reduction, sfu=sfu)
    return budget


def _scale_operand(port: TensorPortContract) -> str:
    name = port.port_name.rsplit(":", 1)[-1]
    if name.startswith(("weight", "shared_weight")) or name in {"scale_b", "x2_scale", "antiquant_scale"}:
        return "weight"
    return "activation"


def _scale_capacity(
    kernel: PhysicalKernelOp, port: TensorPortContract, sibling: TensorPortContract | None,
) -> tuple[SubgraphScaleDemand, int] | None:
    spec = kernel.spec
    weight = _scale_operand(port) == "weight"
    rows: tuple[int, ...] = ()
    if weight and spec.kind == "matrix" and spec.grouped.present:
        grouped = spec.grouped.value
        rows = grouped.group_rows or (
            grouped.routing.value.per_expert_token_counts if grouped.routing.present else ()
        )
    elif spec.kind == "moe_dispatch" and spec.routing.present and port.port_name in {"weight1", "weight2"}:
        rows = spec.routing.value.per_expert_token_counts
    scaled = invocation_tensor_scale_demand(kernel.spec, port, box=(), full_shape=())
    if scaled.present:
        value = scaled.value
        if spec.kind == "vector_norm" and not value.group_size:
            value = replace(value, group_size=spec.quant_group_size)
        if not value.group_size and port.scale_plane in {"per_token_fp32", "per_channel_fp32"} and port.logical_shape:
            group = spec.k if spec.kind == "matrix" and port.port_name == "weight" else port.logical_shape[-1]
            value = replace(value, group_size=group)
        available = port.scale_bytes
        if port.scales.bound_port:
            if sibling is None or sibling.dtype != port.scale_dtype:
                return None
            available = min(available, sibling.physical_bytes)
        runs = value.address_runs or active_group_scale_runs(rows, value.required_physical_scale_bytes)
        physical = value.required_physical_scale_bytes
        if port.scales.expert_banks:
            bank_bytes, tail = divmod(physical, len(port.scales.expert_banks))
            if tail:
                raise ModelingError("grouped_weight_scale_banks_not_uniform")
            runs = tuple(RegionAddressRun(bank * bank_bytes, bank_bytes, 1, bank_bytes)
                         for bank in port.scales.expert_banks if not rows or (0 <= bank < len(rows) and rows[bank]))
            physical = len(runs) * bank_bytes
        return replace(value, address_runs=runs), min(available, physical)
    implicit = implicit_weight_scale_demand(kernel, port)
    if implicit.present:
        value = implicit.value
        return replace(value, address_runs=active_group_scale_runs(
            rows, value.required_physical_scale_bytes,
        )), min(kernel.implicit_weight_scale_bytes, value.required_physical_scale_bytes)
    if port.port_name in _STANDALONE_SCALE_PORTS:
        group = (spec.quant_group_size if spec.kind == "vector_norm" else
                 spec.k if spec.kind == "matrix" and weight else 0)
        packed = port.dtype in _E8M0_DTYPES
        if packed and spec.kind == "matrix" and spec.mx_quant.present and weight:
            group = spec.mx_quant.value.weight_scale_group_size
        size = port.physical_bytes
        logical = port.payload_bytes
        if rows and len(port.logical_shape) > 1 and port.logical_shape[0] == len(rows):
            active = sum(count > 0 for count in rows)
            logical = logical // len(rows) * active
            size = size // len(rows) * active
        return SubgraphScaleDemand(
            port.port_name, port.dtype, "shard_local_requant", logical, size,
            (group or _MX_SCALE_GROUP) if packed else group, _MX_SCALE_PACK if packed else 1,
            address_runs=active_group_scale_runs(rows, size),
        ), size
    return None


def _scale_width_ratio(
    kernel: PhysicalKernelOp, required: SubgraphScaleDemand, capacity: SubgraphScaleDemand,
) -> int:
    required_format, capacity_format = required.format_id.lower(), capacity.format_id.lower()
    if ((_SCALE_FORMATS.get(capacity_format) or _work_dtype(capacity_format))
            == (_SCALE_FORMATS.get(required_format) or _work_dtype(required_format))):
        return 1
    spec = kernel.spec
    if (required.role == "weight" and required_format == "bf16" and capacity_format == "fp32"
            and ((spec.kind == "matrix" and spec.variant == "grouped_swiglu_quant")
                 or (spec.kind == "moe_dispatch" and spec.stage == "fused_dispatch_ffn_combine"
                     and spec.dispatch_dtype == "int8")
                 or (spec.kind == "attention" and spec.prolog.present and spec.query_dtype == "int8"))):
        return int(dtype_bytes(capacity_format) / dtype_bytes(required_format))
    return 0


def _kernel_claims(
    kernel: PhysicalKernelOp, demands: Sequence[SubgraphDemandEntry],
) -> tuple[SubgraphDemandCoverage, ...]:
    outputs = {port.port_name: port for port in kernel.output_ports}
    runs = {binding.port.value: binding.runs for binding in kernel.output_address_runs}
    planes: dict[tuple[str, str, str], tuple[SubgraphScaleDemand, int]] = {}
    spec = kernel.spec
    prolog = spec.prolog if spec.kind == "attention" and spec.variant == "mla_prolog" else EMPTY_SLOT
    for direction, ports in (("input", kernel.input_ports), ("output", kernel.output_ports)):
        siblings = {(port.producer_op_id, port.port_name): port for port in ports}
        bound_planes = {(port.producer_op_id, port.scales.bound_port) for port in ports if port.scales.bound_port}
        for port in ports:
            if (port.producer_op_id, port.port_name) in bound_planes:
                continue
            capacity = _scale_capacity(kernel, port, siblings.get((port.producer_op_id, port.scales.bound_port)))
            if capacity is None:
                continue
            operand = _scale_operand(port)
            producer = port.producer_op_id or kernel.occurrence_key[-1]
            name = port.port_name if operand == "weight" or port.onchip_ub_resident else operand
            if prolog.present and operand == "activation":
                if direction == "input" and port.logical_shape[-1:] == (prolog.value.hidden_size,):
                    name = "token_x"
                elif (port.port_name == "query_norm_out"
                      or port.logical_shape[-1:] == (prolog.value.q_lora_rank,)):
                    name = "query_norm_out"
            planes.setdefault((operand, producer, name), capacity)
    claims = []
    bound_credits: dict[tuple[str, str, str], int] = {}
    for entry in demands:
        scale_bytes = 0
        for required in entry.scale_demands:
            charged = required.required_physical_scale_bytes
            scale_bytes = 0
            covered_runs: set[RegionAddressRun] = set()
            for key, (plane, remaining) in planes.items():
                if (key[0] != required.role or (required.group_size and plane.group_size != required.group_size)
                        or plane.pack_multiple != required.pack_multiple
                        or (required.binding.present and required.binding.value.value != key[2])):
                    continue
                ratio = _scale_width_ratio(kernel, required, plane)
                if not ratio:
                    continue
                if required.address_runs:
                    required_runs = {
                        RegionAddressRun(run.base_byte * ratio, run.stride_bytes * ratio, run.rows, run.row_bytes * ratio)
                        for run in required.address_runs
                    }
                    supplied_runs = set(plane.address_runs)
                    if not supplied_runs or not supplied_runs <= required_runs or covered_runs & supplied_runs:
                        continue
                    covered_runs.update(supplied_runs)
                credited_before = (bound_credits.get(key) or 0) if required.binding.present else 0
                scale_bytes += min(credited_before // ratio, charged - scale_bytes)
                credit = min(remaining // ratio, charged - scale_bytes)
                planes[key] = plane, remaining - credit * ratio
                scale_bytes += credit
                if required.binding.present:
                    bound_credits[key] = credited_before + credit * ratio
                if scale_bytes == required.required_physical_scale_bytes:
                    break
        name = entry.bound_output_port or entry.semantic_role.removeprefix(f"{entry.source_id}:").partition(":")[2]
        output = outputs.get(name)
        if output is not None and entry.payload_prefix_view and _proves_payload_prefix(entry, output, runs.get(name) or ()):
            claims.append(SubgraphDemandCoverage(
                entry.source_id, entry.semantic_role, scale_bytes, entry.required_payload_bytes,
                entry.address_runs, parse_dtype_code(output.dtype), entry.payload_shape,
            ))
            continue
        claims.append(SubgraphDemandCoverage(
            entry.source_id, entry.semantic_role, scale_bytes,
            output.payload_bytes if output is not None else 0,
            runs[name] if output is not None and name in runs else (),
            parse_dtype_code(output.dtype) if output is not None else "",
            Slot.of(output.logical_shape) if output is not None else EMPTY_SLOT,
        ))
    return tuple(claims)


def _proves_payload_prefix(
    entry: SubgraphDemandEntry, port: TensorPortContract, bound_runs: tuple[RegionAddressRun, ...],
) -> bool:
    if not entry.payload_shape.present or not port.logical_shape or entry.required_payload_bytes > port.payload_bytes:
        return False
    shape = entry.payload_shape.value
    if not shape:
        return False
    if len(port.logical_shape) != 1 and (
        port.logical_shape[1:] != shape[1:] or port.logical_shape[0] < shape[0]
    ):
        return False
    return all(
        any(bound.base_byte == required.base_byte == 0 and bound.rows == required.rows == 1
            and required.row_bytes <= bound.row_bytes for bound in bound_runs)
        for required in entry.address_runs
    )


def abi_cube_work(kernel: PhysicalKernelOp) -> tuple[tuple[str, int], ...]:
    """Derive the declared Cube work for typed launches without producer FLOP terms."""
    totals: defaultdict[str, int] = defaultdict(int)
    for (kind, dtype), amount in _kernel_work_budget(kernel).work.items():
        if kind in MATRIX_WORK_KINDS:
            totals[dtype.value] += amount
    return tuple(totals.items())


def abi_rotary_work(kernel: PhysicalKernelOp) -> int:
    """Count declared rotary work from the bound invocation geometry."""
    spec = kernel.spec
    if not isinstance(spec, VectorNormKernelSpec) or not spec.rotary.present:
        return 0
    budget = _KernelWorkBudget()
    _rotary_budget(kernel, spec, budget)
    return sum(budget.work.values())


def _kernel_supply(kernel: PhysicalKernelOp, demands: Sequence[SubgraphDemandEntry]) -> SubgraphKernelSupply:
    if kernel.floating_transpose_precision.present:
        precision = kernel.floating_transpose_precision.value
        if (kernel.abi_binding.aclnn_symbol != "torch_npu.npu_transpose_batchmatmul"
                or tuple(parse_dtype_code(port.dtype) for port in kernel.input_ports[:2])
                != (precision.activation.dst_dtype, precision.weight.dst_dtype)
                or precision.bypassed_conversion in kernel.data_deps):
            raise ModelingError(f"post_lowering_work_conservation_violation:floating_transpose_precision:{kernel.occurrence_key}")
    budget = _kernel_work_budget(kernel)
    declared_cube: defaultdict[DTypeCode, float] = defaultdict(float)
    for dtype, flops in kernel.declared_work.aic_flops:
        if isfinite(flops) and flops > 0:
            declared_cube[_work_dtype(dtype)] += flops
    work: list[SemanticWorkCapacity] = []
    transitions: set[PrecisionTransition] = set()
    for entry in demands:
        for item in entry.semantic_work:
            key = item.kind, _work_dtype(item.dtype)
            if key not in budget.work:
                continue
            amount = min(item.logical_ops, budget.work[key])
            if item.kind in MATRIX_WORK_KINDS:
                amount = min(amount, round(declared_cube[key[1]]))
                declared_cube[key[1]] -= amount
            if amount:
                budget.work[key] -= amount
                work.append(SemanticWorkCapacity(item.kind, item.dtype, amount))
        transitions.update(transition for transition in entry.precision_transitions
                           if PrecisionTransition(_work_dtype(transition.src_dtype), _work_dtype(transition.dst_dtype))
                           in budget.transitions)
    spec = kernel.spec
    return SubgraphKernelSupply(
        kernel.occurrence_key, kernel.abi_binding.abi_id or kernel.abi_binding.aclnn_symbol,
        "sealed_region" if kernel.region_members else spec.kind,
        tuple({source: None for source in (*kernel.source_logical_ids, kernel.occurrence_key[-1])}),
        _kernel_claims(kernel, demands), tuple(work),
        tuple(transitions), is_transport_only=not kernel.region_members and (spec.kind == "collective" or (
            kernel.abi_binding.launch_path == "hccl"
            and not (spec.kind == "moe_dispatch" and spec.stage == "mc2_gemm")
        )),
        is_generic_vector=not kernel.region_members and (
            spec.kind == "vector_norm" and spec.variant == "elementwise_generic"
        ),
    )


@dataclass(frozen=True, slots=True)
class PhysicalRegionMembership:
    """The evaluated operator occurrences owned by a lowered semantic region."""
    region_id: str
    kind: str
    scope: Literal["target", "draft", "vision", "diffusion"]
    stage: int
    layer: int
    op_ids: tuple[str, ...]
    entry_op_ids: tuple[str, ...] = ()
    exit_op_ids: tuple[str, ...] = ()
    replica: int = 0
    die: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "entry_op_ids": encode(self.entry_op_ids),
            "exit_op_ids": encode(self.exit_op_ids),
            "kind": encode(self.kind),
            "layer": encode(self.layer),
            "op_ids": encode(self.op_ids),
            "region_id": encode(self.region_id),
            "scope": encode(self.scope),
            "stage": encode(self.stage),
            "replica": encode(self.replica),
            "die": encode(self.die),
        }


SemanticRegion = PhysicalRegionMembership


@dataclass(frozen=True, slots=True)
class PersistentBufferSpec:
    buffer_id: str
    role: str
    rank: int
    layout: PhysicalTensorLayout

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "buffer_id": encode(self.buffer_id),
            "layout": encode(self.layout),
            "rank": encode(self.rank),
            "role": encode(self.role),
        }


@dataclass(frozen=True, slots=True)
class PhysicalReplayContext:
    """Logical workload facts needed by replay and the resident-memory ledger."""

    logical_phase: StepPhase
    prompt_tokens: int
    context_tokens: int
    batch_size: int
    parallel: ParallelTopology
    speculative: SpeculativeContract
    checkpoint_quant: ResolvedCheckpointQuant
    logical_op_ids: tuple[ReplayOpKey, ...]
    runner_io: bool = False
    graph_capture_keys: tuple[int, ...] = ()
    graph_capture_mode: str = ""
    role: Literal["colocated", "pd_prefill", "pd_decode"] = "colocated"
    requested_feature_essence: bool = False
    primitive_table_envelope: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch_size": encode(self.batch_size),
            "checkpoint_quant": encode(self.checkpoint_quant),
            "context_tokens": encode(self.context_tokens),
            "graph_capture_keys": encode(self.graph_capture_keys),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "logical_op_ids": encode(self.logical_op_ids),
            "logical_phase": encode(self.logical_phase),
            "parallel": encode(self.parallel),
            "primitive_table_envelope": encode(self.primitive_table_envelope),
            "prompt_tokens": encode(self.prompt_tokens),
            "requested_feature_essence": encode(self.requested_feature_essence),
            "role": encode(self.role),
            "runner_io": encode(self.runner_io),
            "speculative": encode(self.speculative),
        }


@dataclass(frozen=True, slots=True)
class SealedRegionProgram:
    """Ordered leaf phases and their physical handoff and residency costs."""

    phases: tuple[LeafExecutionProgram, ...]
    handoff_ms: float
    phase_handoffs_ms: Slot[tuple[float, ...]] = EMPTY_SLOT
    memory_delta: MemoryFootprintDelta = field(default_factory=MemoryFootprintDelta)

    def __post_init__(self) -> None:
        phase_handoffs = self.phase_handoffs_ms.value_or(())
        if not self.phases or (self.phase_handoffs_ms.present and len(phase_handoffs) != len(self.phases)):
            raise ModelingError("sealed_region_phase_count_mismatch")
        if any(not isfinite(ms) or ms < 0.0 for ms in (self.handoff_ms, *phase_handoffs)):
            raise ModelingError("sealed_region_invalid_handoff")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "phases": encode(self.phases),
            "handoff_ms": encode(self.handoff_ms),
            "phase_handoffs_ms": encode(self.phase_handoffs_ms),
            "memory_delta": encode(self.memory_delta),
        }


@dataclass(frozen=True, slots=True)
class ReplayScopeSpec:
    scope_kind: Literal["single_step", "multi_step_window"] = "single_step"
    window_steps: int = 1
    terminal_lag_mode: TerminalLagMode = TerminalLagMode.READER_EPILOGUE_DRAIN
    step_scope: Literal["model", "body", "subgraph"] = "model"

    def __post_init__(self) -> None:
        if type(self.window_steps) is not int or self.window_steps < 1:
            raise ModelingError("invalid_replay_scope_window_steps")
        if self.scope_kind == "single_step" and self.window_steps != 1:
            raise ModelingError("single_step_replay_scope_requires_one_step")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "scope_kind": encode(self.scope_kind),
            "window_steps": encode(self.window_steps),
            "terminal_lag_mode": encode(self.terminal_lag_mode),
            "step_scope": encode(self.step_scope),
        }


@dataclass(frozen=True, slots=True)
class SealedDiePhysics:
    rank: int
    node: int
    package: int
    service_class: int
    arch_preset: str
    l2_capacity_bytes: int
    memory_access: Slot[ReplayPhysicsRecord]
    stars: Slot[ReplayStars]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rank": encode(self.rank),
            "node": encode(self.node),
            "package": encode(self.package),
            "service_class": encode(self.service_class),
            "arch_preset": encode(self.arch_preset),
            "l2_capacity_bytes": encode(self.l2_capacity_bytes),
            "memory_access": encode(self.memory_access),
            "stars": encode(self.stars),
        }


@dataclass(frozen=True, slots=True)
class SealedPlacementPhysics:
    hardware_env_sha256: str
    die_count: int
    total_hbm_bytes: int
    interconnect_topology_sha256: str
    dies: tuple[SealedDiePhysics, ...] = ()
    stage_ranks: tuple[tuple[tuple[int, int], tuple[int, ...]], ...] = ()
    node_count: int = 0
    host_dma_rates: tuple[HostDmaRateEntry, ...] = ()
    host_dma_paths: tuple[tuple[int, tuple[str, ...], tuple[str, ...]], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "hardware_env_sha256": encode(self.hardware_env_sha256),
            "die_count": encode(self.die_count),
            "total_hbm_bytes": encode(self.total_hbm_bytes),
            "interconnect_topology_sha256": encode(self.interconnect_topology_sha256),
            "dies": encode(self.dies),
            "stage_ranks": encode(self.stage_ranks),
            "node_count": encode(self.node_count),
            "host_dma_rates": encode(self.host_dma_rates),
            "host_dma_paths": encode(self.host_dma_paths),
        }


@dataclass(frozen=True, slots=True)
class SealedRunnerTransfers:
    index_bytes: int
    query_offsets_bytes: int
    logits_offsets_bytes: int
    state_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "index_bytes": encode(self.index_bytes),
            "query_offsets_bytes": encode(self.query_offsets_bytes),
            "logits_offsets_bytes": encode(self.logits_offsets_bytes),
            "state_bytes": encode(self.state_bytes),
        }


@dataclass(frozen=True, slots=True)
class SealedRunnerSchedule:
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
    host_dispatch_policy: str
    stream_concurrency: int
    submission: SubmissionScheduleSpec = SubmissionScheduleSpec()
    runner_io: bool = False
    transfers_by_replica: tuple[tuple[int, SealedRunnerTransfers], ...] = ()
    synchronize_full_replay: bool = False
    synchronize_full_draft_replay: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_mode": encode(self.capture_mode),
            "host_dispatch_policy": encode(self.host_dispatch_policy),
            "stream_concurrency": encode(self.stream_concurrency),
            "submission": encode(self.submission),
            "runner_io": encode(self.runner_io),
            "transfers_by_replica": encode(self.transfers_by_replica),
            "synchronize_full_replay": encode(self.synchronize_full_replay),
            "synchronize_full_draft_replay": encode(self.synchronize_full_draft_replay),
        }


@dataclass(frozen=True, slots=True)
class SealedCapacityState:
    usable_hbm_ratio: float
    kv_pool_blocks: int
    kv_block_bytes: int
    resident_weight_bytes: int
    resident_baseline: Slot[ResidentMemoryLedger] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if not 0.0 < self.usable_hbm_ratio <= 1.0:
            raise ModelingError("invalid_sealed_capacity_usable_hbm_ratio")
        if any(type(value) is not int or value < 0 for value in (
            self.kv_pool_blocks, self.kv_block_bytes, self.resident_weight_bytes,
        )):
            raise ModelingError("invalid_sealed_capacity_nonnegative_integer")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "usable_hbm_ratio": encode(self.usable_hbm_ratio),
            "kv_pool_blocks": encode(self.kv_pool_blocks),
            "kv_block_bytes": encode(self.kv_block_bytes),
            "resident_weight_bytes": encode(self.resident_weight_bytes),
            "resident_baseline": encode(self.resident_baseline),
        }


@dataclass(frozen=True, slots=True)
class SealedPrimitiveSupply:
    primitive_table_sha256: str
    provenance_sha256: str
    matched_band_count: int
    table_envelope: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "primitive_table_sha256": encode(self.primitive_table_sha256),
            "provenance_sha256": encode(self.provenance_sha256),
            "matched_band_count": encode(self.matched_band_count),
            "table_envelope": encode(self.table_envelope),
        }


@dataclass(frozen=True, slots=True, order=True)
class PhysicalPortBinding:
    port_name: str
    producer_op_id: str
    producer_port_name: str
    dtype: DTypeCode

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "physical_port_binding_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "port_name": encode(self.port_name), "producer_op_id": encode(self.producer_op_id),
            "producer_port_name": encode(self.producer_port_name), "dtype": encode(self.dtype),
        }


PhysicalPortBindings = tuple[PhysicalPortBinding, ...]
AdmittedOccurrences = tuple[tuple[int, OccurrenceKey, PhysicalPortBindings], ...]


def executable_port_bindings(
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
) -> AdmittedOccurrences:
    return tuple(
        (rank, op.occurrence_key, tuple(sorted(
            PhysicalPortBinding(
                port.port_name, port.producer_op_id, port.producer_port_name, parse_dtype_code(port.dtype),
            )
            for port in op.input_ports
        )))
        for rank, kernels in kernels_by_rank for op in kernels
    )


@dataclass(frozen=True, slots=True)
class SealedExecutionEnvelope:
    replay_scope: ReplayScopeSpec
    placement_physics: SealedPlacementPhysics
    runner_schedule: SealedRunnerSchedule
    capacity_state: SealedCapacityState
    primitive_supply: SealedPrimitiveSupply
    implementation_manifest_sha256: str
    logical_admission_sha256: str = ""
    admitted_occurrences: AdmittedOccurrences = ()
    logical_roots: tuple[ReplayOpKey, ...] = ()
    logical_graph_payload_sha256: str = ""
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    provenance_tier: ProvenanceTier = ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    five_tuple_key: Slot[FiveTupleKey] = EMPTY_SLOT
    scope_sha256: str = ""
    ledger_sha256: str = ""
    subgraph_demand_sha256: str = ""
    pre_contraction_demand_sha256: str = ""

    def __post_init__(self) -> None:
        _validate_admission_commitment(
            self.admission_mode, self.provenance_tier, self.five_tuple_key, self.scope_sha256, self.ledger_sha256,
        )

    def with_port_bindings(self, graph_sha256: str, occurrences: AdmittedOccurrences) -> SealedExecutionEnvelope:
        return replace(self, admitted_occurrences=occurrences,
                       logical_admission_sha256=canonical_sha256((graph_sha256, self.logical_roots, occurrences)))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replay_scope": encode(self.replay_scope),
            "placement_physics": encode(self.placement_physics),
            "runner_schedule": encode(self.runner_schedule),
            "capacity_state": encode(self.capacity_state),
            "primitive_supply": encode(self.primitive_supply),
            "implementation_manifest_sha256": encode(self.implementation_manifest_sha256),
            "logical_admission_sha256": encode(self.logical_admission_sha256),
            "admitted_occurrences": encode(self.admitted_occurrences),
            "logical_roots": encode(self.logical_roots),
            "logical_graph_payload_sha256": encode(self.logical_graph_payload_sha256),
            "admission_mode": encode(self.admission_mode),
            "provenance_tier": encode(self.provenance_tier),
            "five_tuple_key": encode(self.five_tuple_key),
            "scope_sha256": encode(self.scope_sha256),
            "ledger_sha256": encode(self.ledger_sha256),
            "subgraph_demand_sha256": encode(self.subgraph_demand_sha256),
            "pre_contraction_demand_sha256": encode(self.pre_contraction_demand_sha256),
        }


def _validate_cache_port_role(kernel: PhysicalKernelOp, port: TensorPortContract) -> None:
    if kernel.family != "cache_store" or port.port_name not in _CACHE_INPUT_PORT_NAMES | {"key", "value"}:
        return
    opposite = _VALUE_PORT_ROLES if port.port_name in {"key", "key_cache"} else _KEY_PORT_ROLES
    producer_role = port.producer_op_id.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    if port.producer_port_name in opposite or producer_role in opposite:
        raise ModelingError(f"cache_port_role_mismatch:{kernel.occurrence_key}:{port.port_name}")


def _validate_live_occurrences(
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...], logical_roots: tuple[ReplayOpKey, ...],
) -> None:
    by_key = {kernel.occurrence_key: kernel for _, kernels in kernels_by_rank for kernel in kernels}
    by_id: dict[ReplayOpKey, list[OccurrenceKey]] = defaultdict(list)
    for key in by_key:
        by_id[key[0], key[-1]].append(key)
    parents: dict[OccurrenceKey, set[OccurrenceKey]] = {}
    for key, kernel in by_key.items():
        replica, stage, rank, _ = key
        lineage = {parent for port in kernel.input_ports
                   if (parent := (replica, stage, rank, port.producer_op_id)) in by_key}
        for dep in (*kernel.data_deps, *kernel.control_deps):
            local = replica, stage, rank, dep
            lineage.update((local,) if local in by_key else by_id.get((replica, dep), ()))
        parents[key] = lineage
    roots = set(logical_roots)
    pending = [key for key, kernel in by_key.items() if (key[0], key[-1]) in roots or any(
        (key[0], source) in roots and (key[0], source) not in by_id for source in kernel.source_logical_ids
    ) or (kernel.family == "aicpu_comm" and key[-1].endswith(".aicpu_comm")
          and (key[0], key[-1].removesuffix(".aicpu_comm")) in by_id)]
    live: set[OccurrenceKey] = set()
    while pending:
        key = pending.pop()
        if key not in live:
            live.add(key)
            pending.extend(parents[key] - live)
    if dead := by_key.keys() - live:
        raise DeadObligationNodeError(f"dead_physical_obligation_nodes:{sorted(dead)}")


@dataclass(frozen=True, slots=True)
class StructuralAliasWitness:
    occurrence: OccurrenceKey
    producer: OccurrenceKey
    producer_port: str
    port: str
    payload_bytes: int
    address_runs: tuple[RegionAddressRun, ...]
    dtype: DTypeCode
    logical_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "structural_alias_witness_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "occurrence": encode(self.occurrence), "producer": encode(self.producer),
            "producer_port": encode(self.producer_port), "port": encode(self.port),
            "payload_bytes": encode(self.payload_bytes), "address_runs": encode(self.address_runs),
            "dtype": encode(self.dtype), "logical_shape": encode(self.logical_shape),
        }


def _structural_claim(
    entry: SubgraphDemandEntry, witnesses: Mapping[tuple[OccurrenceKey, str], StructuralAliasWitness],
    kernels: Mapping[OccurrenceKey, PhysicalKernelOp], lineage: Mapping[OccurrenceKey, OccurrenceKey],
) -> SubgraphDemandCoverage:
    source = entry.replica, entry.pp_stage, entry.die, entry.source_id
    _, _, name = entry.semantic_role.removeprefix(f"{entry.source_id}:").partition(":")
    witness = witnesses[source, name]
    producer, port_name = witness.producer, witness.producer_port
    seen = {source}
    while (producer, port_name) in witnesses and producer not in seen:
        seen.add(producer)
        parent = witnesses[producer, port_name]
        producer, port_name = parent.producer, parent.producer_port
    parent_kernel = kernels.get(lineage.get(producer) or producer)
    backing = 0
    if parent_kernel is not None:
        backing = max((
            port.physical_bytes for port in parent_kernel.output_ports if port.port_name == port_name
        ), default=0)
    end = max((
        item.base_byte + (item.rows - 1) * item.stride_bytes + item.row_bytes for item in witness.address_runs
    ), default=0)
    if backing < end:
        return SubgraphDemandCoverage(entry.source_id, entry.semantic_role)
    return SubgraphDemandCoverage(
        entry.source_id, entry.semantic_role, payload_bytes=witness.payload_bytes, address_runs=witness.address_runs,
        payload_dtype=witness.dtype, payload_shape=Slot.of(witness.logical_shape),
    )


@dataclass(frozen=True, slots=True)
class PhysicalKernelPlan:
    logical_graph_sha256: str
    hardware_env: ResolvedHardwareEnv
    stack_id: str
    rewrite_plan_digest: str
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]
    semantic_regions: tuple[PhysicalRegionMembership, ...]
    persistent_buffers: tuple[PersistentBufferSpec, ...]
    feature_plan: Slot[ResolvedFeaturePlan] = field(default_factory=Slot.empty)
    resolved_deployment_sha256: str = ""
    resolved_scheduling: Slot[tuple[Slot[DispatchEnvelopeSpec], CaptureBoundaryPolicy]] = field(
        default_factory=Slot.empty
    )
    abi_snapshot_digest: str = ""
    workload_binding_sha256: str = ""
    memory_bindings_sha256: str = ""
    sparse_span_digest: str = ""
    capture_segments: tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...] = ()
    requests_by_replica: tuple[tuple[int, tuple[ReplayRequestView, ...]], ...] = ()
    capture_declarations: tuple[tuple[ReplayOpKey, PhysicalCaptureDeclaration], ...] = ()
    directed_wire_cuts_us: tuple[tuple[ReplayOpKey, float], ...] = ()
    replay_context: Slot[PhysicalReplayContext] = field(default_factory=Slot.empty)
    sealed_leaf_programs: tuple[tuple[OccurrenceKey, LeafExecutionProgram], ...] = ()
    sealed_region_programs: tuple[tuple[OccurrenceKey, SealedRegionProgram], ...] = ()
    execution_envelope: Slot[SealedExecutionEnvelope] = field(default_factory=Slot.empty)
    subgraph_demand: Slot[SubgraphDemandLedger] = field(default_factory=Slot.empty)
    pre_contraction_demand: Slot[SubgraphDemandLedger] = EMPTY_SLOT
    structural_aliases: tuple[StructuralAliasWitness, ...] = ()
    schema_version: Literal["sim.physical_plan/1"] = field(init=False, default="sim.physical_plan/1")

    @property
    def request_views(self) -> Mapping[int, tuple[ReplayRequestView, ...]]:
        return dict(self.requests_by_replica)

    def _validate_subgraph_declarations(self) -> None:
        demand = self.subgraph_demand
        if self.execution_envelope.present:
            digest = self.execution_envelope.value.subgraph_demand_sha256
            if digest and (not demand.present or demand.value.ledger_sha256 != digest):
                raise ModelingError("subgraph_demand_commitment_mismatch")
        required = {
            (entry.replica, entry.pp_stage, entry.die, entry.source_id, entry.semantic_role): entry
            for entry in demand.value.entries
            if entry.has_positive_work_demand or entry.has_positive_scale_demand
        } if demand.present else {}
        aic: defaultdict[OccurrenceKey, int] = defaultdict(int)
        aiv: defaultdict[OccurrenceKey, int] = defaultdict(int)
        scales: defaultdict[OccurrenceKey, int] = defaultdict(int)
        for _, kernels in self.kernels_by_rank:
            for kernel in kernels:
                key = kernel.subgraph_source_key
                op_id = kernel.occurrence_key[-1]
                work = required.get((*key, f"{op_id}:compute"))
                kernel.validate_subgraph_declarations(
                    required_aic=work.required_aic_flops if work is not None else 0,
                    required_aiv=work.required_aiv_ops if work is not None else 0,
                )
                if demand.present:
                    aic[key] += round(kernel.declared_work.total_aic_flops)
                    aiv[key] += round(kernel.declared_work.total_aiv_ops)
                    scales[key] += kernel.implicit_weight_scale_bytes
                    for direction, ports in (("input", kernel.input_ports), ("output", kernel.output_ports)):
                        for index, port in enumerate(ports):
                            entry = required.get((*key, f"{op_id}:{direction}:{index}:{port.port_name}"))
                            implicit = direction == "input" and implicit_weight_scale_demand(kernel, port).present
                            count = kernel.implicit_weight_scale_bytes if implicit else port.scale_bytes
                            if entry is not None and count < entry.required_scale_bytes:
                                raise ModelingError(
                                    f"subgraph_conservation_violation:zero_or_underdeclared_scale_bytes:"
                                    f"{kernel.occurrence_key}:{port.port_name}"
                                )
                            if port.scale_dtype.strip().lower() not in {"", "none"}:
                                scales[key] += port.scale_bytes
        if demand.present:
            envelope = self.execution_envelope.value if self.execution_envelope.present else None
            verify_declared_work_and_scale_conservation(
                demand.value, aic, aiv, scales,
                provenance_tier=envelope.provenance_tier if envelope is not None
                else ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE,
                five_tuple=envelope.five_tuple_key if envelope is not None else EMPTY_SLOT,
                enforcement_mode="strict_fail_closed",
            )

    def verify_work_conservation(self) -> Slot[SubgraphConservationReceipt]:
        envelope = self.execution_envelope.value if self.execution_envelope.present else None
        demand = self.pre_contraction_demand
        if envelope is not None and envelope.pre_contraction_demand_sha256 and (
            not demand.present or demand.value.ledger_sha256 != envelope.pre_contraction_demand_sha256
        ):
            raise ModelingError("post_lowering_work_conservation_violation:demand_commitment_mismatch")
        if not demand.present:
            return EMPTY_SLOT
        entries: defaultdict[OccurrenceKey, list[SubgraphDemandEntry]] = defaultdict(list)
        aliases: defaultdict[OccurrenceKey, list[SubgraphDemandEntry]] = defaultdict(list)
        witnesses = {(item.occurrence, item.port): item for item in self.structural_aliases}
        kernels_by_key = {kernel.occurrence_key: kernel for _, kernels in self.kernels_by_rank for kernel in kernels}
        lineage = dict(demand.value.lineage)
        for entry in demand.value.entries:
            if entry.requires_work_coverage:
                source = entry.replica, entry.pp_stage, entry.die, entry.source_id
                role, _, name = entry.semantic_role.removeprefix(f"{entry.source_id}:").partition(":")
                if (source, name) in witnesses and role in {"alias", "exit"} and source not in kernels_by_key:
                    aliases[source].append(entry)
                else:
                    entries[lineage.get(source) or source].append(entry)

        def supplies() -> Iterator[SubgraphKernelSupply]:
            for _, kernels in self.kernels_by_rank:
                for kernel in kernels:
                    claims = entries.get(kernel.occurrence_key)
                    if claims:
                        yield _kernel_supply(kernel, claims)
                    elif (kernel.spec.kind == "cache_commit" and kernel.spec.state_plane == "index_k"
                          and kernel.logical_attrs.kv_plane_count == Slot.of(1)):
                        _kernel_work_budget(kernel)
            for occurrence, demands in aliases.items():
                alias_claims = tuple(
                    _structural_claim(entry, witnesses, kernels_by_key, lineage) for entry in demands
                )
                yield SubgraphKernelSupply(
                    occurrence, "structural_alias", "structural_alias", (occurrence[-1],), alias_claims,
                )

        return Slot.of(verify_post_lowering_work_conservation(
            demand.value, supplies(),
            provenance_tier=envelope.provenance_tier if envelope is not None
            else ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE,
            five_tuple=envelope.five_tuple_key if envelope is not None else EMPTY_SLOT,
        ))

    def validate_executable_abis(self) -> None:
        """Enforce PortsClosed, INV-CONSERVATION-PHANTOM and INV-LEDGER-PORT-BIJECTION."""
        allow_ideal = self.stack_id == StackReleasePin.IDEAL_TARGET.value
        if self.execution_envelope.present:
            envelope = self.execution_envelope.value
            _validate_admission_commitment(
                envelope.admission_mode, envelope.provenance_tier, envelope.five_tuple_key,
                envelope.scope_sha256, envelope.ledger_sha256,
            )
            forbidden_tier = ProvenanceTier.SEALED_SIMULATION if allow_ideal else ProvenanceTier.THEORETICAL_UPPER_BOUND
            if envelope.provenance_tier == forbidden_tier:
                raise ModelingError(f"physical_plan_provenance_tier_forbidden:{self.stack_id}:{forbidden_tier}")
        self._validate_subgraph_declarations()
        self.verify_work_conservation()
        if not any(kernels for _, kernels in self.kernels_by_rank):
            return
        if not self.execution_envelope.present:
            raise ModelingError("physical_plan_missing_admission_witness")
        envelope = self.execution_envelope.value
        if not (self.logical_graph_sha256 and envelope.logical_admission_sha256 and envelope.admitted_occurrences):
            raise ModelingError("physical_plan_missing_admission_witness")
        if envelope.logical_admission_sha256 != canonical_sha256((
            self.logical_graph_sha256, envelope.logical_roots, envelope.admitted_occurrences,
        )):
            raise ModelingError("physical_plan_invalid_admission_digest")
        if not envelope.logical_graph_payload_sha256 or self.logical_graph_sha256 != logical_boundary_sha256(
            envelope.logical_graph_payload_sha256, envelope.logical_roots,
        ):
            raise ModelingError("physical_plan_invalid_logical_root_commitment")
        if self.sealed_leaf_programs or self.sealed_region_programs:
            occurrences = {kernel.occurrence_key for _, kernels in self.kernels_by_rank for kernel in kernels}
            sealed_keys = (*(key for key, _ in self.sealed_leaf_programs),
                           *(key for key, _ in self.sealed_region_programs))
            if len(sealed_keys) != len(set(sealed_keys)) or not occurrences.issuperset(sealed_keys):
                raise ModelingError("physical_plan_invalid_sealed_occurrences")
        buffers_by_rank: dict[int, dict[str, PersistentBufferSpec]] = defaultdict(dict)
        for buffer in self.persistent_buffers:
            buffers_by_rank[buffer.rank][buffer.buffer_id] = buffer
        seen_ranks: set[int] = set()
        validated_abis: set[int] = set()
        for rank, kernels in self.kernels_by_rank:
            buffers = buffers_by_rank[rank]
            kernels_by_op_id = {op.occurrence_key[-1]: op for op in kernels}
            if rank in seen_ranks or len(kernels_by_op_id) != len(kernels):
                raise ModelingError(f"duplicate_physical_occurrence:{rank}")
            seen_ranks.add(rank)
            valid_producers = kernels_by_op_id.keys() | buffers.keys()
            output_ports_by_op_id = {
                op_id: {port.port_name: port for port in op.output_ports}
                for op_id, op in kernels_by_op_id.items()
            }
            buffer_prefix = f"r{rank}:"
            for kernel in kernels:
                identity = id(kernel.abi_binding)
                if identity not in validated_abis:
                    kernel.validate_executable_abi(allow_ideal=allow_ideal)
                    validated_abis.add(identity)
                if kernel.occurrence_key[2] != rank or len(output_ports_by_op_id[kernel.occurrence_key[-1]]) != len(kernel.output_ports):
                    raise ModelingError(f"invalid_physical_occurrence_ports:{kernel.occurrence_key}")
                for port in kernel.input_ports:
                    producer = port.producer_op_id
                    producers: Set[str] = valid_producers
                    _validate_cache_port_role(kernel, port)
                    # Matrix weights can be implicit ABI operands. Embedding weights own buffers.
                    bound_weight = port.port_name == "weight" and (
                        kernel.family == "embedding" or producer.startswith(buffer_prefix)
                    )
                    if bound_weight or port.port_name in _REQUIRED_PERSISTENT_PORT_NAMES:
                        if not producer:
                            raise ModelingError(
                                f"missing_persistent_input_port_producer:{rank}:{kernel.occurrence_key[-1]}:"
                                f"{port.port_name}"
                            )
                        # A normalization gamma can also come from a gamma-shift kernel.
                        if (bound_weight or port.port_name in _CACHE_INPUT_PORT_NAMES
                                or producer.startswith(buffer_prefix)):
                            producers = buffers.keys()
                    if producer and producer not in producers:
                        raise ModelingError(
                            f"dangling_input_port_producer:{rank}:{kernel.occurrence_key[-1]}:"
                            f"{port.port_name}:{producer}"
                        )
                    if producer in buffers and producer not in kernels_by_op_id:
                        if buffers[producer].layout.dtype != port.dtype:
                            raise ModelingError(f"buffer_port_dtype_mismatch:{producer}:{port.port_name}")
                        continue
                    if not producer:
                        continue
                    out_ports = output_ports_by_op_id[producer]
                    context = f"{rank}:{kernel.occurrence_key[-1]}:{port.port_name}:{producer}"
                    if port.producer_port_name:
                        if port.producer_port_name not in out_ports:
                            raise ModelingError(
                                f"dangling_input_port_producer_port:{context}.{port.producer_port_name}"
                            )
                        output = out_ports[port.producer_port_name]
                        if output.dtype != port.dtype:
                            raise ModelingError(
                                f"input_port_dtype_mismatch:{context}.{port.producer_port_name}:"
                                f"{output.dtype}!={port.dtype}"
                            )
                    else:
                        raise ModelingError(f"missing_input_port_producer_port_name:{context}")

        _validate_live_occurrences(self.kernels_by_rank, envelope.logical_roots)
        if executable_port_bindings(self.kernels_by_rank) != envelope.admitted_occurrences:
            raise ModelingError("physical_port_binding_bijection_mismatch")

    @property
    def physical_plan_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = {
            "abi_snapshot_digest": encode(self.abi_snapshot_digest),
            "capture_declarations": encode(self.capture_declarations),
            "directed_wire_cuts_us": encode(self.directed_wire_cuts_us),
            "execution_envelope": encode(self.execution_envelope),
            "feature_plan": encode(self.feature_plan),
            "hardware_env": encode(self.hardware_env),
            "kernels_by_rank": encode(self.kernels_by_rank),
            "logical_graph_sha256": encode(self.logical_graph_sha256),
            "memory_bindings_sha256": encode(self.memory_bindings_sha256),
            "persistent_buffers": encode(self.persistent_buffers),
            "replay_context": encode(self.replay_context),
            "requests_by_replica": encode(self.requests_by_replica),
            "resolved_deployment_sha256": encode(self.resolved_deployment_sha256),
            "resolved_scheduling": encode(self.resolved_scheduling),
            "rewrite_plan_digest": encode(self.rewrite_plan_digest),
            "schema_version": encode(self.schema_version),
            "semantic_regions": encode(self.semantic_regions),
            "sparse_span_digest": encode(self.sparse_span_digest),
            "stack_id": encode(self.stack_id),
            "workload_binding_sha256": encode(self.workload_binding_sha256),
            "capture_segments": encode(self.capture_segments),
            "sealed_leaf_programs": encode(self.sealed_leaf_programs),
            "sealed_region_programs": encode(self.sealed_region_programs),
            "subgraph_demand": encode(self.subgraph_demand),
            "pre_contraction_demand": encode(self.pre_contraction_demand),
            "structural_aliases": encode(self.structural_aliases),
        }
        return fields
