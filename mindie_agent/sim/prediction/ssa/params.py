# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed parameter contracts and internal records for SSA LogicalGraphBuilder.

[Role] Define immutable, domain-typed primitive parameter dataclasses, sharding
  descriptors, and emitted SSA record containers shared by ``ssa.infer``,
  ``ssa.assemble``, and ``ssa_builder``.
[Invariants] Zero legacy parallel-shape pass-through fields; every parameter
  contract carries only domain semantics, typed layouts, or kernel declarations.
[Timeouts & Locks] Pure frozen dataclass definitions; no I/O or locks.
[Side-Effect Policy] No mutable module state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import (
    leaf_linkage,
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_semantics,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, PortName
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    CrossStreamEventSpec,
    ExplicitPaddingPlan,
    FourLayerTensorGeometry,
    LogicalOpNode,
    LogicalRole,
    PortFourLayerGeometry,
    SourceBoundaryKind,
    StateAliasSpec,
    StateTransactionOp,
    TensorSpec,
)
from mindie_agent.sim.ir.op_semantics import (
    OpAlgebraicSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

_DEFAULT_MX_GROUP_SIZE = 32
_DEFAULT_MX_SCALE_PACK = 2
_DEFAULT_MATRIX_SPLIT_ALIGNMENT = 16
_VALID_ELEMENT_BIT_WIDTHS = frozenset({1, 2, 4, 8, 16, 32, 64})
_DEFAULT_OUTPUT_PORT, _PAYLOAD_PORT, _SCALES_PORT = PortName("output"), PortName("payload"), PortName("activation_scales")
_RESIDUAL_PORT, _VIEW_PORT, _ELEMENTWISE_FAMILY = PortName("residual"), PortName("src"), OpFamilyId("elementwise")
_LSE_PORT, _SPARSE_INDICES_PORT, _SPARSE_VALUES_PORT = PortName("lse"), PortName("sparse_indices"), PortName("sparse_values")
_SCORES_PORT, _WEIGHT_PORT = PortName("scores"), PortName("weight")
_COS_PORT, _SIN_PORT = PortName("cos"), PortName("sin")
_Q_EMBED_PORT, _K_EMBED_PORT = PortName("q_embed"), PortName("k_embed")
_ZERO_POINT_PORT = PortName("zero_point")
_GDN_DEFAULT_GATING_PORTS = (PortName("g"), PortName("beta"))
_FP32_VARIANCE_TREE = op_semantics.ReductionTreeSpec(
    (-1,), op_semantics.ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32,
    op_semantics.RoundingMode.RNE, op_semantics.SaturationMode.IEEE_OVERFLOW,
)

SsaCollectiveKind: TypeAlias = Literal["allgather", "reduce_scatter", "allreduce", "alltoall", "alltoallv"]
SsaNormKind: TypeAlias = Literal["rmsnorm", "add_rmsnorm", "add_rmsnorm_bias", "layernorm", "gated_rmsnorm"]
SsaAttentionKind: TypeAlias = Literal[
    "attention", "mla", "mla_prolog", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv",
]
SsaIndexerKind: TypeAlias = Literal["indexer", "lightning_indexer", "sparse_indexer", "pooled_indexer", "key_pool"]
SsaCacheStoreKind: TypeAlias = Literal[
    "cache_store", "kv_cache_write", "kv_compress", "kv_compress_epilog",
    "indexer_quant_cache", "indexer_slot_manage", "ssm_state_commit", "token_commit", "cache_transfer",
]
SsaMoeTransportKind: TypeAlias = Literal["mc2_protocol", "moe_transport", "megamoe", "alltoall", "alltoallv"]
SsaMoeRoutingKind: TypeAlias = Literal[
    "routing", "prefix_sum", "topk", "moe_init_routing", "moe_group_list", "moe_unpermute_finalize", "moe_gating_topk",
]
SsaRecurrentKind: TypeAlias = Literal[
    "recurrent_scan", "recurrent_vector", "linear_attention", "conv1d", "causal_conv",
    "causal_conv1d_fn", "gdn_gating", "recover_ssm", "recover_ssm_commit", "ssm_state_commit", "short_convolution",
]
SsaBridgePhase: TypeAlias = LogicalRole | Literal["denoise_step", "draft_prefill"]


@dataclass(frozen=True, slots=True)
class SsaShardingFactor:
    """Typed sharding expansion factor projecting local shape onto unsharded semantic extent."""

    axis: int
    factor: int

    def __post_init__(self) -> None:
        if type(self.axis) is not int or type(self.factor) is not int or self.factor < 1:
            raise ModelingError(f"ssa_sharding_spec_invalid:axis={self.axis}:factor={self.factor}")


class QuantPair(NamedTuple):
    payload: TensorValue
    scale: TensorValue


class NormResult(NamedTuple):
    normed: TensorValue
    residual: Slot[TensorValue] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class MatmulParams:
    weight_shape: tuple[int, int]
    transpose_b: bool = True
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    compute_dtype: Slot[DTypeCode] = EMPTY_SLOT
    accum_dtype: DTypeCode = DTypeCode.FP32
    has_bias: bool = False
    semantic_n: Slot[int] = EMPTY_SLOT
    tile_alignment: int = 1


@dataclass(frozen=True, slots=True)
class GroupedMatmulParams:
    weight_shape: tuple[int, int, int]
    group_rows: tuple[int, ...] = ()
    transpose_b: bool = False
    capacity_rows: Slot[int] = EMPTY_SLOT
    weight_storage_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    weight_layout: op_enums.TensorLayout = "NZ"
    group_list_encoding: Literal["none", "cumsum", "count", "key_value"] = "count"
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    compute_dtype: Slot[DTypeCode] = EMPTY_SLOT
    accum_dtype: DTypeCode = DTypeCode.FP32
    has_bias: bool = False
    epilogue: Slot[op_domain_contracts.MatrixEpilogueContract] = EMPTY_SLOT
    mx_quant: Slot[leaf_specs.MxQuantEpilogueParams] = EMPTY_SLOT
    tile_alignment: int = 1


SsaCollectivePadPolicy: TypeAlias = Literal["forbid", "explicit_pad"]
SsaRotaryMode: TypeAlias = Literal["sincos_table", "apply_qk"]


@dataclass(frozen=True, slots=True)
class CollectiveParams:
    kind: SsaCollectiveKind
    axis: MeshAxisName
    group_size: int
    dim: int = 0
    ordered_group_ranks: tuple[int, ...] = ()
    received_extent: Slot[int] = EMPTY_SLOT
    padded_extent: Slot[int] = EMPTY_SLOT
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT
    pad_policy: SsaCollectivePadPolicy = "forbid"
    valid_extent: Slot[int] = EMPTY_SLOT
    padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class DynamicQuantParams:
    payload_dtype: DTypeCode
    scale_dtype: DTypeCode
    group: int = 0
    pack: int = 1
    mx_block: bool = False
    return_zero_point: bool = False
    zero_point_dtype: DTypeCode = DTypeCode.FP32
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()


@dataclass(frozen=True, slots=True)
class NormParams:
    kind: SsaNormKind
    has_residual: bool = False
    eps: Slot[float] = EMPTY_SLOT
    gamma_offset: float = 0.0
    has_weight: bool = True
    has_norm_bias: bool = False
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    primary_output: PortName = _DEFAULT_OUTPUT_PORT


@dataclass(frozen=True, slots=True)
class NarrowParams:
    axis: int
    start: int
    length: int


@dataclass(frozen=True, slots=True)
class PermuteParams:
    axes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ReshapeParams:
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class VectorSsaParams:
    terms: tuple[VectorTermBinding, ...]
    input_ports: tuple[PortName, ...]
    output_bindings: tuple[tuple[PortName, PortName], ...] = ()
    independent_rows: int = 0
    situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT
    compute_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class AttentionParams:
    kind: SsaAttentionKind
    v_head_dim: int = 0
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    return_lse: bool = False
    kv_layout: op_enums.TensorLayout = "ND"
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT
    attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT
    semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT
    global_kv_rows: Slot[int] = EMPTY_SLOT
    physical_query_rows: Slot[int] = EMPTY_SLOT
    physical_heads: Slot[int] = EMPTY_SLOT
    physical_kv_rows: Slot[int] = EMPTY_SLOT
    lse_dtype: DTypeCode = DTypeCode.FP32
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()


@dataclass(frozen=True, slots=True)
class SparseIndexerParams:
    kind: SsaIndexerKind
    spec: leaf_specs.SparseIndexerKernelSpec
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    return_values: bool = False
    values_dtype: DTypeCode = DTypeCode.FP32
    semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT
    msa_head_major: bool = False
    output_ports: Slot[tuple[PortName, PortName]] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class AttentionMetadataParams:
    metadata_call: op_domain_contracts.NativeCallDeclaration
    heads: int
    head_dim: int
    sel_topk: int = 0
    sequences: tuple[op_contracts.SequenceLengthPair, ...] = ()
    schedule: Slot[op_enums.MetadataSchedule] = EMPTY_SLOT
    region_csa: bool = False
    batch_query_grid: bool = False


@dataclass(frozen=True, slots=True)
class CompressedCachePlaneSpec:
    """One heterogeneous compressed cache output plane with optional scale tensor."""

    port: PortName
    dtype: DTypeCode
    trailing_dims: tuple[int, ...]
    scale_port: Slot[PortName] = EMPTY_SLOT
    scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    scale_group_size: int = 0
    scale_pack: int = 1


@dataclass(frozen=True, slots=True)
class CacheStoreParams:
    kind: SsaCacheStoreKind
    cache_format: Slot[op_contracts.CacheRepresentation] = EMPTY_SLOT
    cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT
    direct_cache_write: bool = False
    kv_plane_count: Slot[int] = EMPTY_SLOT
    kv_layout: op_enums.TensorLayout = "ND"
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    row_bytes: Slot[int] = EMPTY_SLOT
    emit_output: bool = True
    compressed_planes: tuple[CompressedCachePlaneSpec, ...] = ()
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()


@dataclass(frozen=True, slots=True)
class RotaryParams:
    """RoPE ``cos/sin`` table generation or heterogeneous ``(q, k)`` rotary application."""

    mode: SsaRotaryMode = "apply_qk"
    rope_dim: int = 0
    cos_dtype: Slot[DTypeCode] = EMPTY_SLOT
    sin_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()


@dataclass(frozen=True, slots=True)
class FillParams:
    """In-place (zero-output) or value-producing tensor fill."""

    target_shape: tuple[int, ...]
    dtype: DTypeCode
    inplace: bool = True


@dataclass(frozen=True, slots=True)
class SyncBarrierParams:
    """Zero-output same-stream synchronization barrier."""

    barrier_role: op_enums.BarrierRole = "input_ready"


@dataclass(frozen=True, slots=True)
class CrossStreamEventParams:
    """Zero-output explicit cross-stream ``record_event`` / ``wait_event`` op."""

    event: CrossStreamEventSpec


@dataclass(frozen=True, slots=True)
class StateTransactionParams:
    """Zero-output state transaction ``begin`` / ``commit`` / ``rollback`` op."""

    transaction: StateTransactionOp


@dataclass(frozen=True, slots=True)
class MoeTransportParams:
    kind: SsaMoeTransportKind
    axis: MeshAxisName
    world_size: int
    stage: Literal["dispatch", "combine", "fused_dispatch_ffn_combine"]
    output_rows: Slot[int] = EMPTY_SLOT
    capacity_rows: Slot[int] = EMPTY_SLOT
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    family: Slot[OpFamilyId] = EMPTY_SLOT
    dispatch_spec: Slot[leaf_specs.MoeDispatchKernelSpec] = EMPTY_SLOT
    megamoe_geometry: Slot[op_contracts.FusedExpertTransportGeometry] = EMPTY_SLOT
    routing: Slot[leaf_linkage.RoutingRealizationContract] = EMPTY_SLOT
    semantics: Slot[op_semantics.MoeRoutingSemantics | op_semantics.CollectiveSemantics] = EMPTY_SLOT
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()
    ungated: bool = False
    mode_one: bool = False


@dataclass(frozen=True, slots=True)
class MoeRoutingParams:
    kind: SsaMoeRoutingKind
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_width: Slot[int] = EMPTY_SLOT
    single_block_launch: Slot[bool] = EMPTY_SLOT
    routing_spec: Slot[leaf_specs.MoeRoutingKernelSpec] = EMPTY_SLOT
    semantics: Slot[op_semantics.MoeRoutingSemantics] = EMPTY_SLOT
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()
    primary_output: PortName = _DEFAULT_OUTPUT_PORT


@dataclass(frozen=True, slots=True)
class RecurrentParams:
    kind: SsaRecurrentKind
    recurrent_spec: Slot[leaf_specs.RecurrentKernelSpec] = EMPTY_SLOT
    semantics: Slot[op_semantics.RecurrentSemantics] = EMPTY_SLOT
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    output_ports: tuple[PortName, ...] = ()
    family: Slot[OpFamilyId] = EMPTY_SLOT
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class NativeVectorParams:
    family: OpFamilyId
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_layout: Slot[TensorLayout] = EMPTY_SLOT
    reduce_axes: tuple[int, ...] = ()
    sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...] = ()

    def __post_init__(self) -> None:
        if self.semantics.present and isinstance(self.semantics.value, VectorSemantics):
            raise ModelingError("ssa_native_vector_disallows_vector_semantics")


SsaPrimitiveParams: TypeAlias = (
    MatmulParams | GroupedMatmulParams | CollectiveParams | DynamicQuantParams | NormParams
    | NarrowParams | PermuteParams | ReshapeParams | VectorSsaParams
    | AttentionParams | SparseIndexerParams | AttentionMetadataParams | CacheStoreParams
    | MoeTransportParams | MoeRoutingParams | RecurrentParams | NativeVectorParams
    | RotaryParams | FillParams | SyncBarrierParams | CrossStreamEventParams | StateTransactionParams
)


def _logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    return math.ceil(math.prod(shape) * dtype_bytes(dtype))


@dataclass(frozen=True, slots=True)
class InferredTensor:
    port: PortName
    dtype: DTypeCode
    layout: TensorLayout
    is_view: bool = False
    requires_materialization: bool = False
    padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    four_layer_geometry: Slot[FourLayerTensorGeometry] = EMPTY_SLOT

    @property
    def shape(self) -> tuple[int, ...]:
        return self.layout.shape

    @property
    def logical_bytes(self) -> int:
        return _logical_bytes(self.layout.shape, self.dtype)


@dataclass(frozen=True, slots=True)
class SsaOpSpec:
    """Inputs to one SSA definition, before publication or graph admission.

    A primitive owns its bindings and defaults. Stack-specific declarations
    may refine them before the builder constructs the logical node. The
    builder alone supplies placement, capture intent, transactions and
    events. Source obligations and provenance belong to later admission.
    """

    op_id: str
    semantic_kind: op_enums.KernelFamily
    role: LogicalRole
    logical_inputs: tuple[TensorSpec, ...]
    logical_outputs: tuple[TensorSpec, ...]
    data_deps: tuple[str, ...]
    control_deps: tuple[str, ...]
    quant_role: op_enums.QuantRole
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    input_producers: tuple[tuple[int, str, str], ...] = ()
    logical_attrs: op_domain_contracts.LogicalOpAttributes = op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES
    ports: op_contracts.OpPortContract = op_contracts.EMPTY_OP_PORT_CONTRACT
    quant: op_contracts.OpQuantContract = op_contracts.EMPTY_OP_QUANT_CONTRACT
    sharding: op_contracts.OpShardingContract = op_contracts.EMPTY_OP_SHARDING_CONTRACT
    execution: op_execution_contracts.OpExecutionContract = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT
    capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT
    requests: tuple[str, ...] = ()
    stream: str = ""
    source_boundary: SourceBoundaryKind = ""
    contraction_members: tuple[LogicalOpNode, ...] = ()
    speculative_role: Slot[leaf_linkage.SpeculativeRole] = EMPTY_SLOT
    port_geometries: tuple[PortFourLayerGeometry, ...] = ()
    state_aliases: tuple[StateAliasSpec, ...] = ()
    padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    is_component_exit: bool = False
    published_call_output_port: Slot[str] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _PrimitiveCall:
    spec: SsaOpSpec
    params: Slot[SsaPrimitiveParams]
    inputs: tuple[tuple[PortName, TensorValue], ...]
    outputs: tuple[TensorValue, ...]
    realizations: tuple[AffinePortRealization, ...]
    recipe: str
    state_transactions: tuple[StateTransactionOp, ...] = ()
    cross_stream_events: tuple[CrossStreamEventSpec, ...] = ()
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT
