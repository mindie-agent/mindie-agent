# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MLA projections, quantization policy and cache banks.

[Role] Provide shared SSA emission, prolog geometry, sparse cache ownership,
  compressor state and dual-bank writes for the MLA layer and its indexer.
[Invariants] Keep logical reads, physical pages and per-step transfers distinct.
  Cache ownership is independent of index selection.
[Timeouts & Locks] In-memory SSA emission only.
[Side-Effect Policy] Append to caller-owned builders and explain accumulators.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.context_parallel import dcp_indexer_sharded
from mindie_agent.sim.catalog.paired_sfa import validate_dcp_cache
from mindie_agent.sim.catalog.quant import lookup_quant_recipe, projection_quant
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    COMPRESSION_PROJECTION_POOL_PASSES,
    CompressionPoolParams,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
)
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    ControlEdgeRecord,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import TensorLayout as IrTensorLayout
from mindie_agent.sim.ir.op_enums import parse_numeric_format
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    RotaryPositionalSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import (
    FourLayerTensorGeometry,
    dense_four_layer_geometry,
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.params import CompressedCachePlaneSpec
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaOpSpec
from mindie_agent.sim.resolve.contracts import KvDtypeKind, MlaPrologContext
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import (
    LayerAttention,
    LayerCacheKind,
    LayerPlan,
    MlaVariant,
    QuantSpec,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import (
    LayerBuildContext,
    ReplicaBuildContext,
    stage_for_layer,
)
from .modes import (
    AttentionQuant,
    CacheAllocator,
    CompressorKind,
    DeploymentRole,
    IndexInput,
    MlaPlane,
    OpKind,
    StepKind,
)
from .modes import MlaPrologMode as MlaPrologMode
from .quantization import ActivationQuantMode, DtypeAlias, QuantPreset, is_bf16
from .spmd import shared_attention_boundary, shared_cache_planes

MlaKvLayout = Literal["PA_BBND", "TURBOQUANT_SFA", "TURBOQUANT_V4"]
MlaFaQuantMode = Literal["none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"]

_PROLOG_SUPPORTED_HIDDEN: Final[frozenset[int]] = frozenset({1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192})
_PROLOG_SUPPORTED_Q_LORA: Final[frozenset[int]] = frozenset({1536, 2048})
_PROLOG_SUPPORTED_NOPE: Final[frozenset[int]] = frozenset({128, 192})
_PROLOG_KV_LORA: Final[int] = 512
_PROLOG_ROPE_DIM: Final[int] = 64
_MLAPO_MAX_TOKENS: Final[int] = 1024
_NZ_INT8_C0: Final[int] = 32
CUBE_TILE_ALIGN: Final[int] = 16
_TURBOQUANT_SCALE_GROUP: Final[int] = 32
_TURBOQUANT_SFA_ROW_BYTES: Final[int] = 386
_TURBOQUANT_V4_ROW_BYTES: Final[int] = 258
_MQSMLA_WINDOW_GROUP: Final[int] = 32
_MQSMLA_COMPRESSED_GROUP: Final[int] = 16
MX_INDEX_DIM: Final = 128
MX_INDEX_GROUP: Final = 32
MX_INDEX_SCALES: Final = MX_INDEX_DIM // MX_INDEX_GROUP
MX_INDEX_ROW_BYTES: Final = MX_INDEX_DIM // 2 + MX_INDEX_SCALES
MX_FOLD_ROWS: Final = 8
MX_INDEX_CACHE: Final = CacheRepresentation(
    "index_k", DTypeCode.MXFP4, scale_dtype=Slot.of(DTypeCode.UINT8),
    group_size=Slot.of(MX_INDEX_GROUP), packed_elements=Slot.of(2), row_bytes=Slot.of(MX_INDEX_ROW_BYTES),
)
MX_INDEX_ABI: Final = LogicalAbiDeclaration(packed_elements=Slot.of(2), mxfp4_indexer_ports=Slot.of(True))
_WEIGHT_QUANT_BF16: Final[int] = 0
_WEIGHT_QUANT_INT8: Final[int] = 2
_WEIGHT_QUANT_MXFP8: Final[int] = 3
_WEIGHT_QUANT_FP8: Final[int] = 4
_KV_QUANT_NONE: Final[int] = 0
_KV_QUANT_PER_TENSOR: Final[int] = 1
_KV_QUANT_PER_TILE: Final[int] = 3
_STATIC_W8A8_MODES: Final[frozenset[str]] = frozenset({QuantPreset.W8A8, QuantPreset.W8A8_STATIC, QuantPreset.W8A8_INT8, QuantPreset.W8A8C8, QuantPreset.W8A8_C8})
_DYNAMIC_W8A8_MODES: Final[frozenset[str]] = frozenset({
    QuantPreset.W8A8_DYNAMIC, QuantPreset.W8A8_DYN, QuantPreset.W8A8_PERTOKEN, QuantPreset.W4A8_DYNAMIC, QuantPreset.W4A8C8, QuantPreset.W4A8_C8,
})
_BF16_WEIGHT_MODES: Final[frozenset[str]] = frozenset({QuantPreset.UNSET, DTypeCode.BF16, DtypeAlias.BFLOAT16, QuantPreset.NONE, QuantPreset.AUTO})
_MXFP8_MODES: Final[frozenset[str]] = frozenset({
    QuantPreset.MXFP8, QuantPreset.MXFP8_W8A8, QuantPreset.MXFP8_DYNAMIC,
    QuantPreset.W8A8_MXFP8, QuantPreset.W8A8_MXFP, QuantPreset.W8A8_MXFP8_DYNAMIC,
    QuantPreset.W4A8_MXFP8, QuantPreset.W4A8_MXFP, QuantPreset.W4A8_MXFP4, QuantPreset.MXFP8_MXFP4,
})
_MXFP4_PRESETS: Final = frozenset({QuantPreset.W4A4_MXFP4, QuantPreset.MXFP4, QuantPreset.MXFP4_ALL})
_MXFP4_FORMATS: Final = frozenset({QuantPreset.MXFP4, DtypeAlias.MX_FP4, DtypeAlias.FP4, DTypeCode.FP4_E2M1})
_FP8_BLOCK_MODES: Final[frozenset[str]] = frozenset({
    DtypeAlias.FP8, DTypeCode.FP8_E4M3, QuantPreset.FP8_BLOCK, QuantPreset.HF_FP8_BLOCK, QuantPreset.FP8_DYNAMIC, QuantPreset.FP8_DYNAMIC_MXFP4_EXPERTS,
})
_TURBOQUANT_KV_TAGS: Final[frozenset[str]] = frozenset({QuantPreset.TURBOQUANT_4BIT_NC, DTypeCode.INT4, DTypeCode.FP4_E2M1})
_FLOAT_FORMATS: Final[frozenset[str]] = frozenset({DTypeCode.BF16, DtypeAlias.BFLOAT16, DTypeCode.FP16, DtypeAlias.FLOAT16, DTypeCode.FP32, DtypeAlias.FLOAT32})
_MIXED_MX_OPT_TOKENS: Final[frozenset[str]] = frozenset({QuantPreset.W4A8_MXFP, QuantPreset.W4A8_MXFP4, QuantPreset.MXFP8_MXFP4, QuantPreset.MXFP4, QuantPreset.W4A4_MXFP4})
_NATIVE_DCP_KV_CODES: Final[frozenset[DTypeCode]] = frozenset({DTypeCode.INT8, DTypeCode.FP8_E4M3})
DSA_INDEXER_AUX_STREAM: Final = "dsa_indexer_aux"
_KV_DTYPE_KIND_MAP: Final[MappingProxyType[DTypeCode, KvDtypeKind]] = MappingProxyType({
    DTypeCode.BF16: "bf16", DTypeCode.INT8: "int8", DTypeCode.FP8_E4M3: "fp8_e4m3",
})


def attach_control_edges(node: SsaOpSpec, pred_ids: Sequence[str]) -> SsaOpSpec:
    """Attach explicit non-duplicate predecessor control edges onto ``node``."""
    added = tuple(p for p in pred_ids if p and p != node.op_id and p not in node.data_deps and p not in node.control_deps)
    if not added:
        return node
    existing = node.ports.control_edges.value_or(())
    seen = {edge.predecessor.value for edge in existing}
    new_edges = (*existing, *(ControlEdgeRecord(NodeId(p)) for p in added if p not in seen))
    return replace(
        node,
        control_deps=(*node.control_deps, *added),
        ports=replace(node.ports, control_edges=Slot.of(new_edges)),
    )


class MlaPassEmitter:
    """Append-only single-pass SSA emitter wrapping ``LogicalGraphBuilder``."""

    __slots__ = (
        "builder", "ctx", "capture", "_cursor", "_nodes",
        "_indexer_tails",
    )

    def __init__(
        self,
        builder: LogicalGraphBuilder,
        ctx: LayerBuildContext,
        capture: Slot[PhysicalCaptureDeclaration],
    ) -> None:
        self.builder = builder
        self.ctx = ctx
        self.capture = capture
        self._nodes: list[LogicalOpNode] = []
        self._indexer_tails: dict[str, None] = {}
        self._cursor = 0

    def flush(
        self,
        customize: Callable[[SsaOpSpec], SsaOpSpec] | None = None,
    ) -> tuple[LogicalOpNode, ...]:
        """Materialize newly emitted builder records once, specialize, and append."""
        rctx = self.ctx.replica_ctx
        new_nodes = self.builder.emit_logical_nodes(
            stage=self.ctx.stage, requests=rctx.request_ids, layer_idx=self.ctx.layer_idx, start=self._cursor,
            configure=customize,
        )
        self._cursor += len(new_nodes)
        for node in new_nodes:
            self.append_external(node)
        return new_nodes

    def append_external(self, node: LogicalOpNode) -> None:
        """Publish the finalized ports and track auxiliary work still awaiting a consumer."""
        if self._indexer_tails:
            for dep in node.data_deps:
                self._indexer_tails.pop(dep, None)
        if node.stream == DSA_INDEXER_AUX_STREAM:
            self._indexer_tails[node.op_id] = None
        self._nodes.append(node)

    @property
    def indexer_tails(self) -> tuple[str, ...]:
        return tuple(self._indexer_tails)

    @property
    def nodes(self) -> tuple[LogicalOpNode, ...]:
        return tuple(self._nodes)


def use_explicit_quant_gemm(qprof: MlaQuantProfile) -> bool:
    """Return True when linear projections require explicit input quantization ops."""
    return qprof.is_static_w8a8 or qprof.is_dynamic_w8a8 or qprof.is_mxfp8 or qprof.uses_mxfp4_weights


def specialize_quant_act_node(node: SsaOpSpec) -> SsaOpSpec:
    """Record work for an already selected quantization primitive."""
    if node.semantic_kind != OpKind.QUANTIZE.value or not node.logical_outputs:
        return node
    pay = node.logical_outputs[0]
    exp_tw = replace(node.execution.token_work, expected_rows=Slot.of(float(pay.shape[0]))) if pay.shape else node.execution.token_work
    return replace(node, execution=replace(node.execution, token_work=exp_tw))


def specialize_quant_gemm_node(
    node: SsaOpSpec,
    qprof: MlaQuantProfile,
    *,
    activation: TensorValue,
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT,
) -> SsaOpSpec:
    """Specialize expected rows and quant scale contracts on a freshly emitted GEMM node."""
    if node.semantic_kind != OpKind.GEMM.value:
        return node
    exp_tw = (
        replace(node.execution.token_work, expected_rows=Slot.of(float(node.logical_outputs[0].shape[0])))
        if (node.logical_outputs and node.logical_outputs[0].shape)
        else node.execution.token_work
    )
    la = replace(node.logical_attrs, linear_role=linear_role) if linear_role.present else node.logical_attrs
    low = replace(node.execution.lowering, linear_role=linear_role) if linear_role.present else node.execution.lowering
    base_ex = replace(node.execution, token_work=exp_tw, lowering=low)
    if not use_explicit_quant_gemm(qprof) or node.quant.weight_dtype.value_or(DTypeCode.BF16) == DTypeCode.BF16:
        return replace(node, logical_attrs=la, execution=base_ex)
    if qprof.uses_mxfp4_weights:
        if activation.dtype != qprof.mx_activation_dtype:
            raise ModelingError(f"mla_mxfp4_payload_required:{node.op_id}:{activation.dtype.value}")
        return replace(
            node, logical_attrs=la, execution=base_ex, quant=replace(
                node.quant, linear_method=Slot.of("mx_fp4"),
                weight_layout=Slot.of("ND" if activation.dtype == DTypeCode.FP4_E2M1 else "NZ"),
                activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
                weight_scale_format=Slot.of(DTypeCode.FP8_E8M0), activation_group_size=Slot.of(32),
            ),
        )
    if activation.quant == ActivationQuantMode.STATIC_PER_TENSOR.value:
        q_up = replace(
            node.quant, activation_quant_mode=Slot.of("static_per_tensor"),
            scale_format=Slot.of(DTypeCode.FP32), weight_scale_format=Slot.of(DTypeCode.FP32),
        )
        return replace(node, logical_attrs=la, quant=q_up, execution=base_ex)
    q_up = (
        replace(
            node.quant,
            activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            weight_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            activation_group_size=Slot.of(32),
        )
        if qprof.is_mxfp8
        else replace(
            node.quant,
            activation_scale_format=Slot.of(DTypeCode.FP32),
            weight_scale_format=Slot.of(DTypeCode.FP32),
        )
    )
    return replace(node, logical_attrs=la, quant=q_up, execution=base_ex)


def specialize_partial_rotary_node(
    node: SsaOpSpec,
    *,
    tokens: int,
    heads: int,
    head_dim: int,
    rope_dim: int,
    act_dtype: DTypeCode,
) -> SsaOpSpec:
    """Bind a partial rotary op to 4D CANN ``InplacePartialRotaryMul``."""
    pr_sym = SymbolName("InplacePartialRotaryMul")
    nd_lay = Slot.of(TensorLayoutDeclaration(format="ND"))
    view_g = TensorGeometry(PortName("input"), Slot.of(act_dtype), Slot.of((tokens, 1, heads, head_dim)), layout=nd_lay)
    cos_g = TensorGeometry(PortName("cos"), Slot.of(DTypeCode.FP32), Slot.of((tokens, 1, 1, rope_dim)), layout=nd_lay)
    sin_g = TensorGeometry(PortName("sin"), Slot.of(DTypeCode.FP32), Slot.of((tokens, 1, 1, rope_dim)), layout=nd_lay)
    pr_nc = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.InplacePartialRotaryMul),
        implementation=Slot.of("inplace_partial_rotary_mul"),
        inputs=(view_g, cos_g, sin_g),
        outputs=(view_g,),
        native_kinds=("InplacePartialRotaryMul",),
    )
    return replace(
        node,
        semantics=Slot.of(RotaryPositionalSemantics("interleaved_1d", rope_dim, (), "cached_cos_sin_index")),
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pr_sym)),
        ports=replace(node.ports, tensor_inputs=(view_g, cos_g, sin_g), tensor_outputs=(view_g,), native_tensor_view=Slot.of(view_g)),
        execution=replace(
            node.execution,
            attention=replace(node.execution.attention, rotary_dim=Slot.of(rope_dim), head_dim=Slot.of(head_dim)),
            lowering=replace(
                node.execution.lowering,
                native_kind=Slot.of(pr_sym),
                kernel=Slot.of(pr_sym),
                native_call=Slot.of(pr_nc),
                native_implementation=Slot.of(pr_nc),
            ),
        ),
    )


def compressor_norm_weight(em: MlaPassEmitter, name: str, width: int) -> TensorValue:
    """Expose the FP32 checkpoint vector consumed inside the weighted compressor."""
    port = PortName("norm_weight")
    weight = TensorGeometry(port, Slot.of(DTypeCode.FP32), Slot.of((width,)))
    value, = em.builder.native_vector(
        (), family=OpFamilyId("view"), name=name,
        native_call=Slot.of(NativeCallDeclaration(outputs=(weight,))),
    )
    em.flush(customize=lambda node: replace(
        node, ports=replace(
            node.ports, primary_output=Slot.of(port), materialization=Slot.of("view"),
            source_input=Slot.of(PortName("model_parameter")), materialized=Slot.of(True),
        ),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, launch_count=Slot.of(0))),
    ))
    return value


def specialize_compressor_pool_node(
    node: SsaOpSpec,
    *,
    is_gated_ring: bool,
    conv_alias: StateAliasSpec | None,
    pool_params: CompressionPoolParams,
    compress_ratio: int,
    tokens: int,
    act_dtype: DTypeCode,
) -> SsaOpSpec:
    aliases = (conv_alias,) if (conv_alias is not None and not is_gated_ring) else node.state_aliases
    if not is_gated_ring:
        # The native weighted compressor consumes every KV/gate projection,
        # including an unfinished window. It also receives the RMSNorm weight.
        # Only the cache publication is masked by completed windows.
        pool_params = replace(
            pool_params, completed_rows=tokens, index_pool=False,
            projection_passes=Slot.of(COMPRESSION_PROJECTION_POOL_PASSES),
        )
    kdecl = replace(
        node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(),
        compression_pool=Slot.of(pool_params),
    )
    attn_c = replace(node.execution.attention, compress_ratio=Slot.of(compress_ratio))
    if is_gated_ring:
        pool_sym = SymbolName("_pool_kernel")
        attn_c = replace(attn_c, valid_store_rows=Slot.of(pool_params.completed_rows))
        tw_c = replace(node.execution.token_work, token_aligned_rows=Slot.of(tokens))
        low = replace(
            node.execution.lowering,
            semantic_family=Slot.of(OpFamilyId("elementwise")),
            kernel=Slot.of(pool_sym),
            native_kind=EMPTY_SLOT,
            native_kinds=(SymbolName("ZerosLike"), pool_sym),
            native_implementation=EMPTY_SLOT,
        )
        return replace(
            node, state_aliases=aliases,
            logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
            quant=replace(node.quant, input_format=Slot.of(act_dtype), output_format=Slot.of(act_dtype), state_dtype=Slot.of(DTypeCode.FP32)),
            execution=replace(node.execution, attention=attn_c, kernels=Slot.of(kdecl), token_work=tw_c, lowering=low),
        )
    comp_sym = SymbolName(cann_symbols.Compressor)
    low = replace(
        node.execution.lowering,
        semantic_family=Slot.of(OpFamilyId("elementwise")),
        native_kind=Slot.of(comp_sym),
    )
    return replace(
        node, state_aliases=aliases,
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(comp_sym)),
        quant=replace(node.quant, input_format=Slot.of(act_dtype), output_format=Slot.of(act_dtype), state_dtype=Slot.of(DTypeCode.FP32)),
        execution=replace(node.execution, attention=attn_c, kernels=Slot.of(kdecl), lowering=low),
    )


def specialize_compressor_ring_node(node: SsaOpSpec, conv_alias: StateAliasSpec | None) -> SsaOpSpec:
    ring_sym = SymbolName("_cache_update_kernel")
    aliases = (conv_alias,) if conv_alias is not None else node.state_aliases
    low = replace(
        node.execution.lowering,
        semantic_family=Slot.of(OpFamilyId("cache_store")),
        native_kind=Slot.of(ring_sym),
        kernel=Slot.of(ring_sym),
        native_implementation=EMPTY_SLOT,
    )
    return replace(
        node, state_aliases=aliases,
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(ring_sym)),
        quant=replace(node.quant, input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32), state_dtype=Slot.of(DTypeCode.FP32)),
        execution=replace(node.execution, lowering=low),
    )


@dataclass(frozen=True, slots=True)
class MlaQuantProfile:
    """Resolved orthogonal precision & KV compression profile for one MLA layer."""

    quant_method: str
    weight_dtype: DTypeCode
    act_dtype: DTypeCode
    kv_dtype: DTypeCode
    index_dtype: DTypeCode
    is_static_w8a8: bool
    is_dynamic_w8a8: bool
    is_mxfp8: bool
    is_fp8_block: bool
    is_turboquant: bool
    fa_quant_mode: MlaFaQuantMode
    kv_layout: MlaKvLayout
    weight_quant_mode: int | Literal["w4a4_mxfp4", "w4a8_mxfp"]
    kv_cache_quant_mode: int

    @property
    def uses_mxfp4_weights(self) -> bool:
        return self.weight_dtype == DTypeCode.FP4_E2M1

    @property
    def mx_activation_dtype(self) -> DTypeCode:
        return DTypeCode.FP4_E2M1 if self.weight_quant_mode == QuantPreset.W4A4_MXFP4.value else DTypeCode.FP8_E4M3


@dataclass(frozen=True, slots=True)
class CompressedCacheResult:
    """Outputs of TurboQuant multi-plane or MQSMLA dual-bank cache emitters."""

    primary_kv: TensorValue
    secondary_kv: TensorValue | None
    scale_plane: TensorValue | None
    rope_plane: TensorValue | None
    kv_read_geometries: tuple[PortFourLayerGeometry, ...]
    cache_representations: tuple[CacheRepresentation, ...]
    comp_normed: TensorValue | None = None
    has_conv_state: bool = False
    window_dtype: DTypeCode = DTypeCode.BF16
    compressed_dtype: DTypeCode = DTypeCode.BF16
    dsa_tail_ids: tuple[str, ...] = ()


def is_mqsmla_plan(plan: LayerPlan) -> bool:
    """Return True when ``plan`` declares MQSMLA window-compressed latent MQA."""
    return plan.uses_latent_mqa and plan.uses_window_compressed_cache


def owner_stage_for_layer(rctx: ReplicaBuildContext, stage: int, owner_layer_id: int) -> int:
    """Resolve the PP stage owning ``owner_layer_id`` (falls back to ``stage`` for PP=1)."""
    partition = rctx.scenario.parallel.pp_layer_partition
    if not partition or rctx.scenario.parallel.pp <= 1 or owner_layer_id < 0:
        return stage
    return stage_for_layer(owner_layer_id, partition)


def is_sparse_mla_plan(plan: LayerPlan) -> bool:
    """Return True when ``plan`` uses DSA sparse indexing (owner or shared consumer)."""
    return bool(
        plan.indexer or plan.owns_topk or plan.index_query_per_layer
        or (0 <= plan.index_k_owner_layer_id < plan.index)
        or (0 <= plan.topk_owner_layer_id < plan.index)
    )


def prolog_query_quant_mode(qprof: MlaQuantProfile) -> int:
    """Return CANN-legal ``MlaProlog`` ``query_quant_mode`` coupled to ``kv_cache_quant_mode``."""
    return 1 if qprof.kv_cache_quant_mode == _KV_QUANT_PER_TENSOR else 0


def prolog_cache_mode(prolog_mode: MlaPrologMode, qprof: MlaQuantProfile) -> Literal["paged", "packed_latent"]:
    """Return CANN ``MlaProlog`` ``cache_mode`` (``packed_latent`` for tile-128 C8/FP8 KV)."""
    return "packed_latent" if (prolog_mode != MlaPrologMode.MLAPO and qprof.kv_cache_quant_mode == _KV_QUANT_PER_TILE) else "paged"


def make_paged_kv_geom(
    *, seq_lens: tuple[int, ...], num_blocks: int, block_size: int, head_dim: int,
    dtype: DTypeCode, pool_id: BufferName, access_mode: Literal["read", "write", "read_write"],
    storage_layout: IrTensorLayout = "PA_BBND",
) -> FourLayerTensorGeometry:
    """Construct canonical 4D ``(num_blocks, block_size, 1, head_dim)`` paged geometry."""
    return paged_kv_four_layer_geometry(
        seq_lens=seq_lens, num_blocks=num_blocks, block_size=block_size, kv_heads=1, head_dim=head_dim,
        dtype=dtype, storage_layout=storage_layout, abi_layout="PA_BBND",
        access_mode=access_mode, pool_id=Slot.of(pool_id),
    )


def resolve_effective_index_dtype(rctx: ReplicaBuildContext) -> DTypeCode:
    """Resolve effective DSA indexer cache dtype aligned with checkpoint cache ABI."""
    if rctx.model.quant.present and rctx.model.quant.value.index_dtype.strip().lower() == QuantPreset.MXFP4:
        return DTypeCode.MXFP4
    if is_set(rctx.scenario.spec.opt.indexer_kv_dtype):
        return rctx.index_dtype
    if rctx.model.quant.present and rctx.model.quant.value.index_dtype:
        raw = rctx.model.quant.value.index_dtype.strip().lower()
        if raw in {DTypeCode.BF16, DtypeAlias.BFLOAT16}:
            return DTypeCode.BF16
        if raw in {DTypeCode.FP16, DtypeAlias.FLOAT16}:
            return DTypeCode.FP16
        if raw in {DTypeCode.INT8, DtypeAlias.C8}:
            return DTypeCode.INT8
        if raw in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN}:
            return DTypeCode.FP8_E4M3
    return rctx.index_dtype


def uses_fused_sparse_projections(ctx: LayerBuildContext) -> bool:
    """Return True when dense DSA MLA uses fused ``qkv_a_proj`` / ``k_weights_proj``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    return (
        rctx.scenario.stack_policy_bundle.mla.supports_fused_sparse_projections
        and plan.mla_variant == MlaVariant.LATENT_MLA and plan.cache_kind == LayerCacheKind.DENSE
        and bool(plan.indexer) and bool(plan.owns_index_k) and plan.index_input == IndexInput.HIDDEN
        and not plan.candidate_filter and plan.index_kpool == 1 and plan.compress_ratio <= 1
        and not plan.mla_qkv_a_gate_fused
        and min(plan.q_lora_rank, plan.kv_lora_rank, plan.qk_rope_head_dim) > 0
    )


def resolve_mla_quant_profile(rctx: ReplicaBuildContext, plan: LayerPlan) -> MlaQuantProfile:
    """Resolve orthogonal quantization, KV compression, and FA-quant settings from ``rctx``."""
    q = rctx.scenario.quant
    qm = q.quant_method.strip().lower()
    attn_qm = qm.partition("+")[0].strip()
    kv_raw = q.kv_cache_dtype.strip().lower()
    is_c8_kv = kv_raw in {DTypeCode.INT8, DtypeAlias.C8, QuantPreset.INT8_C8} or rctx.kv_dtype == DTypeCode.INT8
    pcp = max(1, rctx.scenario.parallel.pcp)
    a3_static_sparse_w8a8 = (
        rctx.scenario.stack_policy_bundle.mla.supports_static_sparse_w8a8_prolog
        and pcp <= 1
        and attn_qm in {QuantPreset.W8A8, QuantPreset.W8A8_STATIC, QuantPreset.W8A8_INT8, QuantPreset.W8A8_DYNAMIC, QuantPreset.W8A8_DYN, QuantPreset.W8A8_PERTOKEN}
        and plan.mla_variant == MlaVariant.LATENT_MLA
        and plan.cache_kind == LayerCacheKind.DENSE
        and bool(plan.mla_do_rope)
        and plan.q_lora_rank > 0
        and any(lp.indexer for lp in rctx.model.layer_plans)
    )
    is_static_w8a8 = (
        (attn_qm in _STATIC_W8A8_MODES and not is_c8_kv and attn_qm not in {QuantPreset.W8A8C8, QuantPreset.W8A8_C8})
        or a3_static_sparse_w8a8
    )
    is_dynamic_w8a8 = (not is_static_w8a8) and (
        attn_qm in _DYNAMIC_W8A8_MODES
        or (is_c8_kv and attn_qm in _STATIC_W8A8_MODES)
    )
    is_mxfp8 = attn_qm in _MXFP8_MODES
    is_fp8_block = (not is_mxfp8) and (qm in _FP8_BLOCK_MODES or attn_qm in _FP8_BLOCK_MODES)
    is_turboquant = kv_raw in _TURBOQUANT_KV_TAGS or rctx.kv_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}
    mqsmla = is_mqsmla_plan(plan)

    if is_static_w8a8 or is_dynamic_w8a8:
        weight_dt, w_mode = DTypeCode.INT8, _WEIGHT_QUANT_INT8
    elif is_mxfp8:
        weight_dt, w_mode = DTypeCode.FP8_E4M3, _WEIGHT_QUANT_MXFP8
    elif is_fp8_block:
        weight_dt, w_mode = DTypeCode.FP8_E4M3, _WEIGHT_QUANT_FP8
    else:
        weight_dt, w_mode = rctx.act_dtype, _WEIGHT_QUANT_BF16

    fa_mode: MlaFaQuantMode
    kv_layout: MlaKvLayout
    kv_dt = rctx.kv_dtype
    kv_q_mode = _KV_QUANT_NONE
    if is_turboquant:
        kv_dt = DTypeCode.INT4
        fa_mode = "turboquant_v4" if mqsmla else "turboquant_sfa"
        kv_layout = "TURBOQUANT_V4" if mqsmla else "TURBOQUANT_SFA"
        kv_q_mode = _KV_QUANT_PER_TILE
    elif kv_raw in {DTypeCode.INT8, DtypeAlias.C8, QuantPreset.INT8_C8} or rctx.kv_dtype == DTypeCode.INT8:
        kv_dt, fa_mode, kv_layout, kv_q_mode = DTypeCode.INT8, "int8_c8", "PA_BBND", _KV_QUANT_PER_TILE
    elif kv_raw in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN} or rctx.kv_dtype == DTypeCode.FP8_E4M3:
        kv_dt, fa_mode, kv_layout, kv_q_mode = DTypeCode.FP8_E4M3, "fp8", "PA_BBND", _KV_QUANT_PER_TILE
    else:
        fa_mode, kv_layout = "none", "PA_BBND"

    base = MlaQuantProfile(
        quant_method=qm or "bf16",
        weight_dtype=weight_dt,
        act_dtype=rctx.act_dtype,
        kv_dtype=kv_dt,
        index_dtype=resolve_effective_index_dtype(rctx),
        is_static_w8a8=is_static_w8a8,
        is_dynamic_w8a8=is_dynamic_w8a8,
        is_mxfp8=is_mxfp8,
        is_fp8_block=is_fp8_block,
        is_turboquant=is_turboquant,
        fa_quant_mode=fa_mode,
        kv_layout=kv_layout,
        weight_quant_mode=w_mode,
        kv_cache_quant_mode=kv_q_mode,
    )
    if qm in _MXFP4_PRESETS:
        return _mx_projection_profile(rctx, plan, base, "mla.q_a" if plan.q_lora_rank else "mla.q_proj")
    return base


def _mx_projection_profile(
    rctx: ReplicaBuildContext, plan: LayerPlan, base: MlaQuantProfile, category: str,
) -> MlaQuantProfile:
    """The deployed checkpoint can override a global FP4 preset per projection."""
    if not rctx.model.quant.present:
        raise ModelingError(f"mla_missing_mx_quant_spec:{category}")
    projected = projection_quant(rctx.model.quant.value, plan)
    fmt = projected.format_for(category).lower()
    if fmt in _FLOAT_FORMATS:
        return replace(base, weight_dtype=base.act_dtype, weight_quant_mode=_WEIGHT_QUANT_BF16, is_mxfp8=False)
    role = projected.for_category(category)
    activation, scale = role.activation_format.lower(), role.execution_weight_scale_format().lower()
    if scale not in {DTypeCode.FP8_E8M0, DtypeAlias.E8M0, DtypeAlias.UE8M0}:
        raise ModelingError(f"mla_mx_weight_scale:{category}:{scale}")
    fp8 = {"mxfp8", "fp8_e4m3", "fp8_e4m3fn"}
    if fmt in fp8 and activation in fp8:
        return replace(base, weight_dtype=DTypeCode.FP8_E4M3, weight_quant_mode=_WEIGHT_QUANT_MXFP8, is_mxfp8=True)
    if fmt in _MXFP4_FORMATS and activation in (_MXFP4_FORMATS | fp8):
        return replace(
            base, weight_dtype=DTypeCode.FP4_E2M1, is_mxfp8=False,
            weight_quant_mode="w4a4_mxfp4" if activation in _MXFP4_FORMATS else "w4a8_mxfp",
        )
    raise ModelingError(f"mla_mx_projection_format:{category}:{fmt}:{activation}")


def _has_explicit_mla_category_rule(qspec: QuantSpec, plan: LayerPlan, category: str) -> bool:
    parent = category.split(".", 1)[0]
    if category in qspec.exclusions or parent in qspec.exclusions or "attn" in qspec.exclusions:
        return True
    if any(str(k) in {category, parent} for k, _ in qspec.category_overrides):
        return True
    return projection_quant(qspec, plan).format_for(category).strip().lower() != qspec.weight_format.strip().lower()


def resolve_mla_linear_quant_profile(
    rctx: ReplicaBuildContext, plan: LayerPlan, base: MlaQuantProfile, category: str,
) -> MlaQuantProfile:
    """Honor checkpoint ``exclusions``/``category_overrides``/``layer_quant_overrides`` per MLA projection."""
    opt_qm = rctx.scenario.quant.quant_method.strip().lower()
    if opt_qm in _MXFP4_PRESETS:
        return _mx_projection_profile(rctx, plan, base, category)
    if is_set(rctx.scenario.spec.opt.quant) and opt_qm in _FLOAT_FORMATS:
        return MlaQuantProfile(
            quant_method=rctx.act_dtype.value, weight_dtype=rctx.act_dtype, act_dtype=rctx.act_dtype,
            kv_dtype=base.kv_dtype, index_dtype=base.index_dtype, is_static_w8a8=False, is_dynamic_w8a8=False,
            is_mxfp8=False, is_fp8_block=False, is_turboquant=base.is_turboquant, fa_quant_mode=base.fa_quant_mode,
            kv_layout=base.kv_layout, weight_quant_mode=_WEIGHT_QUANT_BF16, kv_cache_quant_mode=base.kv_cache_quant_mode,
        )
    qspec: QuantSpec | None = None
    explicit_opt = is_set(rctx.scenario.spec.opt.quant) and opt_qm not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}
    explicit_qspec = is_set(rctx.scenario.spec.opt.quant_spec)
    if explicit_qspec and rctx.scenario.model_spec.quant.present and _has_explicit_mla_category_rule(rctx.scenario.model_spec.quant.value, plan, category):
        qspec = rctx.scenario.model_spec.quant.value
    elif explicit_opt:
        rec = lookup_quant_recipe(opt_qm, native_dtype=rctx.act_dtype.value)
        if rec.found and _has_explicit_mla_category_rule(rec.value.spec, plan, category):
            qspec = rec.value.spec
        elif rctx.scenario.model_spec.quant.present and _has_explicit_mla_category_rule(rctx.scenario.model_spec.quant.value, plan, category):
            qspec = rctx.scenario.model_spec.quant.value
        elif rctx.model.quant.present and _has_explicit_mla_category_rule(rctx.model.quant.value, plan, category):
            qspec = rctx.model.quant.value
    elif rctx.scenario.model_spec.quant.present and _has_explicit_mla_category_rule(rctx.scenario.model_spec.quant.value, plan, category):
        qspec = rctx.scenario.model_spec.quant.value
    elif rctx.model.quant.present:
        qspec = rctx.model.quant.value
    if qspec is None:
        return base
    fmt = projection_quant(qspec, plan).format_for(category).strip().lower()
    if fmt in _FLOAT_FORMATS:
        return MlaQuantProfile(
            quant_method=rctx.act_dtype.value, weight_dtype=rctx.act_dtype, act_dtype=rctx.act_dtype,
            kv_dtype=base.kv_dtype, index_dtype=base.index_dtype, is_static_w8a8=False, is_dynamic_w8a8=False,
            is_mxfp8=False, is_fp8_block=False, is_turboquant=base.is_turboquant, fa_quant_mode=base.fa_quant_mode,
            kv_layout=base.kv_layout, weight_quant_mode=_WEIGHT_QUANT_BF16, kv_cache_quant_mode=base.kv_cache_quant_mode,
        )
    return base


def validate_mla_ngp_contracts(ctx: LayerBuildContext, qprof: MlaQuantProfile) -> None:
    """Enforce fail-closed NGP contracts for A3 colocated FAKQ, TQ4 indexer, and SFA DCP."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    scen = rctx.scenario
    policy_bundle = scen.stack_policy_bundle
    mla_policy, qc_policy = policy_bundle.mla, policy_bundle.quant_cache
    model = rctx.model
    dcp, tp, pcp = scen.parallel.dcp, scen.parallel.tp, scen.parallel.pcp
    has_any_indexer = any(lp.indexer for lp in model.layer_plans)
    has_mla_indexer = is_sparse_mla_plan(plan) or has_any_indexer
    mqsmla = is_mqsmla_plan(plan)

    # 1. A3 colocated dense MLA INT8 KV (FAKQ / MlaProlog require PD decode role).
    if (
        mla_policy.int8_kv_requires_kv_view_split
        and scen.serving.deployment_role == DeploymentRole.COLOCATED.value
        and qprof.kv_dtype == DTypeCode.INT8
        and plan.mla_variant == MlaVariant.LATENT_MLA
        and not has_mla_indexer
    ):
        raise ModelingError(
            f"a3_colocated_mla_int8_kv_unsupported:fa_quant_and_mla_prolog_require_pd_decode:{scen.hardware.sku}:role={scen.serving.deployment_role}"
        )

    # 2. A2/A3 DS-V4 window-compressed TurboQuant4 requires explicit indexer_kv_dtype='int8' BEFORE kv_cache_store.
    if (
        (not qc_policy.supports_fp8_kv_and_compute)
        and qprof.is_turboquant
        and mqsmla
    ):
        raw_idx_dt = scen.spec.opt.indexer_kv_dtype
        idx_explicit = is_set(raw_idx_dt) and isinstance(raw_idx_dt, str)
        idx_dtype = raw_idx_dt.strip().lower() if isinstance(raw_idx_dt, str) else ""
        if not idx_explicit or idx_dtype != DTypeCode.INT8:
            raise ModelingError(
                f"turboquant_dsv4_requires_explicit_int8_indexer_kv_dtype:{scen.hardware.sku}:"
                f"indexer_kv_dtype={idx_dtype or 'unset'}:explicit={idx_explicit}"
            )

    # 3. SFA DCP must equal TP when sfa_dcp_sharded_indexer is disabled.
    sfa_sparse = has_mla_indexer or model.cache_policy.cache_allocator == CacheAllocator.PAIRED_SFA.value
    eff_sharded_idx = (
        scen.moe_comm.sfa_dcp_sharded_indexer
        if is_set(scen.spec.opt.sfa_dcp_sharded_indexer)
        else dcp_indexer_sharded(model, Slot.of(rctx.runtime))
    )
    if (
        dcp > 1
        and sfa_sparse
        and not eff_sharded_idx
        and dcp not in {pcp, tp * pcp}
    ):
        raise ModelingError(f"sfa_dcp_must_equal_tp:dcp={dcp},pcp={pcp},tp={tp}")

    # 4. NGP#19 paired_sfa DCP>1 mixed-MX requires native C8 or FP8 KV cache.
    if dcp > 1:
        kv_str = qprof.kv_dtype.value
        validate_dcp_cache(model, dcp, kv_str)
        opt_qm = scen.quant.quant_method.strip().lower()
        if (
            model.cache_policy.cache_allocator == CacheAllocator.PAIRED_SFA.value
            and has_any_indexer
            and any(lp.attention == LayerAttention.KDA for lp in model.layer_plans)
            and opt_qm in _MIXED_MX_OPT_TOKENS
            and qprof.kv_dtype not in _NATIVE_DCP_KV_CODES
        ):
            raise ModelingError(f"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv:{kv_str}:dcp={dcp}")


def resolve_mla_prolog_mode(ctx: LayerBuildContext, qprof: MlaQuantProfile) -> MlaPrologMode:
    """Resolve MLAPO / MlaPrologV3 / MlaPrologV4 / Decomposed purely from ``stack_policy_bundle``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    scen = rctx.scenario
    # PCP prefill must AllGather uncompressed (tokens, kv_lora+rope) across PCP
    # ranks before KV scatter and attention, so fused scatter prologs do not apply.
    if scen.parallel.pcp > 1 and rctx.step.phase == StepKind.PREFILL.value:
        return MlaPrologMode.DECOMPOSED
    if qprof.uses_mxfp4_weights or (qprof.quant_method in _MXFP4_PRESETS and any(
        resolve_mla_linear_quant_profile(rctx, plan, qprof, role).weight_dtype != qprof.weight_dtype
        for role in ("mla.q_a", "mla.kv_a", "mla.q_b")
    )):
        return MlaPrologMode.DECOMPOSED
    mla_policy = scen.stack_policy_bundle.mla
    mlapo_opt = scen.spec.opt.mlapo
    explicit_mlapo_opt = bool(mlapo_opt) if is_set(mlapo_opt) else None
    shape_eligible = (
        plan.q_lora_rank in _PROLOG_SUPPORTED_Q_LORA
        and plan.kv_lora_rank == _PROLOG_KV_LORA
        and plan.qk_rope_head_dim == _PROLOG_ROPE_DIM
        and plan.qk_nope_head_dim in _PROLOG_SUPPORTED_NOPE
        and rctx.model.hidden_size in _PROLOG_SUPPORTED_HIDDEN
    )
    attn_qm = qprof.quant_method.partition("+")[0].strip()
    can_bf16_prolog = (
        qprof.weight_quant_mode == _WEIGHT_QUANT_BF16
        and attn_qm in _BF16_WEIGHT_MODES
        and qprof.kv_cache_quant_mode == _KV_QUANT_NONE
    )
    kv_dtype_kind: KvDtypeKind = "other"
    if qprof.kv_dtype in _KV_DTYPE_KIND_MAP:
        kv_dtype_kind = _KV_DTYPE_KIND_MAP[qprof.kv_dtype]
    selected = mla_policy.select_prolog_mode(
        mla_policy,
        MlaPrologContext(
            explicit_mlapo_opt=explicit_mlapo_opt,
            mlapo_enabled=bool(scen.moe_comm.mlapo_enabled),
            is_latent_dense_mla=(plan.mla_variant == MlaVariant.LATENT_MLA and plan.cache_kind == LayerCacheKind.DENSE),
            is_turboquant=qprof.is_turboquant,
            mla_qkv_a_gate_fused=bool(plan.mla_qkv_a_gate_fused),
            shape_eligible=shape_eligible,
            act_dtype_bf16=(qprof.act_dtype == DTypeCode.BF16),
            active_tokens=rctx.active_tokens,
            is_decode_like=(rctx.step.phase in {StepKind.DECODE, StepKind.VERIFY}),
            is_sparse=is_sparse_mla_plan(plan),
            mla_do_rope=bool(plan.mla_do_rope),
            is_fp8_block=qprof.is_fp8_block,
            is_mxfp8=qprof.is_mxfp8,
            is_static_w8a8=qprof.is_static_w8a8,
            is_dynamic_w8a8=qprof.is_dynamic_w8a8,
            is_w4a8_or_w4a16=(QuantPreset.W4A8 in attn_qm or QuantPreset.W4A16 in attn_qm),
            weight_quant_int8=(qprof.weight_quant_mode == _WEIGHT_QUANT_INT8),
            can_bf16_prolog=can_bf16_prolog,
            kv_dtype_kind=kv_dtype_kind,
            pcp=max(1, scen.parallel.pcp),
            deployment_role=scen.serving.deployment_role,
        ),
    )
    return MlaPrologMode(selected)


def _nz_int8_shape(rows: int, cols: int) -> tuple[int, int, int, int]:
    return (1, ceil(cols / _NZ_INT8_C0), ceil(rows / CUBE_TILE_ALIGN) * CUBE_TILE_ALIGN, _NZ_INT8_C0)


def build_mlapo_native_call_4d(
    *, tokens: int, hidden: int, local_q_heads: int, q_lora: int, kv_lora: int,
    nope_dim: int, rope_dim: int, num_blocks: int, block_size: int,
) -> NativeCallDeclaration:
    """Build exact 4D CANN ``aclnnMlaPreprocess`` ABI port declaration (fixes 2D/3D mismatch)."""
    bf16, i8, i32, f32 = DTypeCode.BF16, DTypeCode.INT8, DTypeCode.INT32, DTypeCode.FP32
    nz = Slot.of(TensorLayoutDeclaration(format="FRACTAL_NZ"))
    dqkv_w, uq_w = q_lora + kv_lora + rope_dim, local_q_heads * (nope_dim + rope_dim)
    sincos_4d = (tokens, 1, 1, rope_dim)
    kv_pool_4d, kr_pool_4d = (num_blocks, block_size, 1, kv_lora), (num_blocks, block_size, 1, rope_dim)
    ins: tuple[tuple[str, DTypeCode, tuple[int, ...]], ...] = (
        ("input", bf16, (tokens, hidden)), ("quant_scale_0", bf16, (1,)), ("quant_offset_0", i8, (1,)),
        ("wdqkv", i8, _nz_int8_shape(dqkv_w, hidden)), ("bias_0", i32, (dqkv_w,)),
        ("gamma_1", bf16, (q_lora,)), ("beta_1", bf16, (q_lora,)), ("quant_scale_1", bf16, (1,)),
        ("quant_offset_1", i8, (1,)), ("gamma_2", bf16, (kv_lora,)),
        ("sin", bf16, sincos_4d), ("cos", bf16, sincos_4d), ("sin_2", bf16, sincos_4d), ("cos_2", bf16, sincos_4d),
        ("kv_cache", bf16, kv_pool_4d), ("slot_mapping", i32, (tokens,)),
        ("wuq", i8, _nz_int8_shape(uq_w, q_lora)), ("bias_1", i32, (uq_w,)),
        ("wuk", bf16, (local_q_heads, nope_dim, kv_lora)), ("descale_0", f32, (dqkv_w,)), ("descale_1", f32, (uq_w,)),
        ("ctkv_scale", bf16, (1,)), ("q_nope_scale", bf16, (1,)),
    )
    outs: tuple[tuple[str, DTypeCode, tuple[int, ...]], ...] = (
        ("q_out", bf16, (tokens, local_q_heads, kv_lora)), ("kv_cache_out", bf16, kv_pool_4d),
        ("q_rope_out", bf16, (tokens, local_q_heads, rope_dim)), ("kr_cache_out", bf16, kr_pool_4d),
        ("norm", bf16, (tokens, q_lora)),
    )
    return NativeCallDeclaration(
        inputs=tuple(TensorGeometry(PortName(n), Slot.of(dt), Slot.of(sh), layout=nz if n in {"wdqkv", "wuq"} else EMPTY_SLOT) for n, dt, sh in ins ),
        outputs=tuple(TensorGeometry(PortName(n), Slot.of(dt), Slot.of(sh)) for n, dt, sh in outs),
        native_kinds=("MlaPreprocess",),
    )


def build_mla_prolog_port_geometries(
    *, prefix: str, tokens: int, q_lens: tuple[int, ...], local_q_heads: int, kv_lora: int, rope_dim: int,
    num_blocks: int, block_size: int, max_model_len: int, act_dtype: DTypeCode, kv_dtype: DTypeCode,
    prolog_mode: MlaPrologMode, do_rope: bool,
) -> tuple[PortFourLayerGeometry, ...]:
    """Attach exact 4-layer tensor geometries (4D sin/cos & 4D paged KV) onto fused prolog nodes."""
    geoms: list[PortFourLayerGeometry] = []
    kv_write = make_paged_kv_geom(seq_lens=q_lens, num_blocks=num_blocks, block_size=block_size, head_dim=kv_lora, dtype=kv_dtype, pool_id=BufferName(f"{prefix}.mla_kv_pool"), access_mode="write", )
    kr_write = make_paged_kv_geom(seq_lens=q_lens, num_blocks=num_blocks, block_size=block_size, head_dim=rope_dim, dtype=act_dtype, pool_id=BufferName(f"{prefix}.mla_kr_pool"), access_mode="write", )
    q_out_geom = dense_four_layer_geometry((tokens, local_q_heads, kv_lora), act_dtype, access_mode="write")
    q_rope_geom = dense_four_layer_geometry((tokens, local_q_heads, rope_dim), act_dtype, access_mode="write")
    if do_rope:
        sincos = rotary_sincos_four_layer_geometry(tokens=tokens, rope_dim=rope_dim, dtype=act_dtype, max_positions=Slot.of(max_model_len), pool_id=Slot.of(BufferName(f"{prefix}.rope_sincos_pool")), )
        rope_ports = ("sin", "cos", "sin_2", "cos_2") if prolog_mode == MlaPrologMode.MLAPO else ("rope_sin", "rope_cos")
        geoms.extend(PortFourLayerGeometry(PortName(p), "input", sincos) for p in rope_ports)
    if prolog_mode == MlaPrologMode.MLAPO:
        geoms.extend((
            PortFourLayerGeometry(PortName("kv_cache"), "inout", kv_write),
            PortFourLayerGeometry(PortName("kv_cache_out"), "output", kv_write),
            PortFourLayerGeometry(PortName("kr_cache_out"), "output", kr_write),
            PortFourLayerGeometry(PortName("q_out"), "output", q_out_geom),
            PortFourLayerGeometry(PortName("q_rope_out"), "output", q_rope_geom),
        ))
    else:
        geoms.extend((
            PortFourLayerGeometry(PortName("kv_cache_ref"), "inout", kv_write),
            PortFourLayerGeometry(PortName("kr_cache_ref"), "inout", kr_write),
            PortFourLayerGeometry(PortName("query_out"), "output", q_out_geom),
            PortFourLayerGeometry(PortName("query_rope_out"), "output", q_rope_geom),
        ))
    return tuple(geoms)


def prolog_native_symbol(prolog_mode: MlaPrologMode) -> str:
    """Return canonical CANN ABI symbol string for ``prolog_mode``."""
    if prolog_mode == MlaPrologMode.MLAPO:
        return "MlaPreprocess"
    if prolog_mode == MlaPrologMode.PROLOG_V4:
        return cann_symbols.MlaPrologV4WeightNz
    return cann_symbols.MlaPrologV3WeightNz


def resolve_effective_kv_lens(
    rctx: ReplicaBuildContext,
    plan: LayerPlan,
    *,
    has_indexer: bool,
    index_topk: int,
) -> tuple[int, ...]:
    """Compute active per-sequence KV tokens touched by attention (never the full pool!)."""
    mqsmla = is_mqsmla_plan(plan)
    effective: list[int] = []
    for seq_len in rctx.seq_lens:
        if mqsmla and plan.window > 0:
            win_toks = min(seq_len, plan.window)
            if plan.compress_ratio > 0:
                cmp_toks = seq_len // max(1, plan.compress_ratio)
                if has_indexer and index_topk > 0:
                    cmp_toks = min(cmp_toks, index_topk)
                effective.append(max(1, win_toks + cmp_toks) if seq_len > 0 else 0)
            else:
                effective.append(win_toks)
        elif has_indexer and index_topk > 0:
            effective.append(min(seq_len, index_topk))
        else:
            effective.append(seq_len)
    return tuple(effective)


def fold_index_cache(em: MlaPassEmitter, rows: int, block_size: int, owner: LayerPlan) -> str:
    """Copy only fresh keys and scales into the candidate source's eight-row twin."""
    ctx, b = em.ctx, em.builder
    if owner.candidate_block_size != MX_FOLD_ROWS or block_size % MX_FOLD_ROWS:
        raise ModelingError(f"mx_index_fold_block_size:{owner.candidate_block_size}:{block_size}")
    if owner.index == ctx.layer_idx:
        store = NodeId(f"{ctx.prefix}.index_cache_store")
        key = b.input("key", (rows, MX_INDEX_DIM), DTypeCode.FP4_E2M1, producer=store, port=PortName("key_cache"))
        scale = b.input("scale", (rows, MX_INDEX_SCALES), DTypeCode.FP8_E8M0, producer=store, port=PortName("index_scales"))
    else:
        key = b.input("key", (rows, MX_INDEX_DIM // 2), DTypeCode.UINT8,
                      producer=NodeId(f"{ctx.prefix}.index_k_{owner.index}_import"))
        scale = b.input("scale", (rows, MX_INDEX_SCALES), DTypeCode.UINT8,
                        producer=NodeId(f"{ctx.prefix}.index_scale_{owner.index}_import"))
    state = StateHandleId(f"{ctx.prefix}.folded_index")
    b.declare_state(state, "dsa_index", initial_version=0, native_layer_id=Slot.of(owner.index))
    alias = b.advance_state_alias(
        state, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.folded_index_pool")),
    )
    # Fold into the indexer's separate byte buffer. The original index store
    # already owns the paged key cache and its slot mapping.
    folded, = b.cache_store_multi(
        key, extra_inputs=((PortName("scale"), scale),), kind="cache_store", cache_kind=Slot.of("indexer"),
        compressed_planes=(CompressedCachePlaneSpec(PortName("folded_cache"), DTypeCode.UINT8, (MX_INDEX_ROW_BYTES,)),),
        state_aliases=(alias,), name="index_cache_fold", kv_layout="PA_BBND", kv_plane_count=Slot.of(1),
    )
    symbol = "fold_indexer_cache_rows"
    kind = Slot.of(SymbolName(symbol))
    group_shape = (ceil(rows / MX_FOLD_ROWS), 1, MX_FOLD_ROWS * MX_INDEX_ROW_BYTES)
    call = NativeCallDeclaration(
        abi_id=Slot.of("_fold_indexer_rows"), native_kinds=(symbol,),
        inputs=(
            TensorGeometry(PortName("slots_ptr"), Slot.of(DTypeCode.INT32), Slot.of((rows, 2))),
            TensorGeometry(PortName("key_ptr"), Slot.of(DTypeCode.UINT8), Slot.of((rows, MX_INDEX_DIM // 2)),
                           producer=Slot.of(NodeId(key.producer)), producer_port=Slot.of(PortName("key_cache" if owner.index == ctx.layer_idx else "var"))),
            TensorGeometry(PortName("scale_ptr"), Slot.of(DTypeCode.UINT8), Slot.of((rows, MX_INDEX_SCALES)),
                           producer=Slot.of(NodeId(scale.producer)), producer_port=Slot.of(PortName("index_scales" if owner.index == ctx.layer_idx else "var"))),
        ),
        outputs=(TensorGeometry(PortName("folded_ptr"), Slot.of(DTypeCode.UINT8), Slot.of(group_shape),
                                layout=Slot.of(TensorLayoutDeclaration(format="PA_BBND"))),),
    )
    # The per-plane import publishes logical "output" from the native
    # in-place "var". Keep each port name in its own namespace.
    views = (
        call.inputs[0], replace(call.inputs[1], producer_port=Slot.of(PortName(str(key.output)))),
        replace(call.inputs[2], producer_port=Slot.of(PortName(str(scale.output)))),
    )
    em.flush(customize=lambda node: replace(
        node, capture=em.capture,
        logical_attrs=replace(node.logical_attrs, native_kind=kind, source_views=views),
        ports=replace(node.ports, source_views=views),
        execution=replace(
            node.execution, lowering=replace(node.execution.lowering, native_kind=kind, native_implementation=Slot.of(call)),
            kernels=Slot.of(replace(node.execution.kernels.value_or(KernelExecutionDeclarations()), write_rows=Slot.of(rows))),
            attention=replace(node.execution.attention, valid_store_rows=Slot.of(rows)),
            memory=replace(node.execution.memory, cache_row_bytes=Slot.of(float(MX_INDEX_ROW_BYTES))),
        ),
    ))
    return folded.producer


def emit_turboquant_multi_plane_cache(
    em: MlaPassEmitter,
    ctx: LayerBuildContext,
    *,
    kv_c: TensorValue,
    k_pe_rot: TensorValue | None,
    qprof: MlaQuantProfile,
    kv_lora: int,
    rope_dim: int,
    effective_kv_lens: tuple[int, ...],
) -> CompressedCacheResult:
    """Emit TurboQuant heterogeneous multi-plane compressed KV + scale pools via ``cache_store_multi``."""
    builder, rctx, plan = em.builder, ctx.replica_ctx, ctx.plan
    kv_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
    builder.declare_state(kv_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    payload_pool, scale_pool, rope_pool = BufferName(f"{ctx.prefix}.tq_compressed_kv_pool"), BufferName(f"{ctx.prefix}.tq_scale_pool"), BufferName(f"{ctx.prefix}.tq_rope_pool")
    kv_alias = builder.advance_state_alias(kv_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(payload_pool))
    scale_cols = max(1, ceil(kv_lora / _TURBOQUANT_SCALE_GROUP))
    row_bytes = _TURBOQUANT_V4_ROW_BYTES if qprof.fa_quant_mode == AttentionQuant.TURBOQUANT_V4.value else _TURBOQUANT_SFA_ROW_BYTES

    planes: list[CompressedCachePlaneSpec] = [
        CompressedCachePlaneSpec(
            port=PortName("compressed_kv"), dtype=DTypeCode.INT4, trailing_dims=(1, kv_lora),
            scale_port=Slot.of(PortName("kv_scales")), scale_dtype=Slot.of(DTypeCode.BF16), scale_group_size=_TURBOQUANT_SCALE_GROUP,
        )
    ]
    if k_pe_rot is not None and plan.mla_do_rope:
        planes.append(CompressedCachePlaneSpec(port=PortName("k_rope"), dtype=rctx.act_dtype, trailing_dims=(1, rope_dim)))

    write_geoms: list[PortFourLayerGeometry] = [
        PortFourLayerGeometry(PortName("kv_cache"), "inout", make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=DTypeCode.INT4, pool_id=payload_pool, access_mode="write", storage_layout=qprof.kv_layout)),
        PortFourLayerGeometry(PortName("kv_scales"), "output", make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=scale_cols, dtype=DTypeCode.BF16, pool_id=scale_pool, access_mode="write")),
    ]
    extra_in: list[tuple[PortName, TensorValue]] = []
    if k_pe_rot is not None and plan.mla_do_rope:
        write_geoms.append(PortFourLayerGeometry(PortName("kr_cache"), "inout", make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=rope_dim, dtype=rctx.act_dtype, pool_id=rope_pool, access_mode="write")))
        extra_in.append((PortName("k_pe"), k_pe_rot))

    cache_rep = CacheRepresentation(
        region="mla_kv", dtype=DTypeCode.INT4, group_size=Slot.of(_TURBOQUANT_SCALE_GROUP), packed_elements=Slot.of(2), scale_dtype=Slot.of(DTypeCode.BF16),
        suffix_elements=Slot.of(rope_dim) if plan.mla_do_rope else EMPTY_SLOT, suffix_dtype=Slot.of(rctx.act_dtype) if plan.mla_do_rope else EMPTY_SLOT,
    )
    outputs = builder.cache_store_multi(
        kv_c, kind="kv_compress", compressed_planes=tuple(planes), cache_format=Slot.of(cache_rep), cache_kind=Slot.of("mla"),
        kv_plane_count=Slot.of(len(planes)), kv_layout=qprof.kv_layout, row_bytes=Slot.of(row_bytes),
        extra_inputs=tuple(extra_in), port_geometries=tuple(write_geoms), state_aliases=(kv_alias,), name="kv_cache_store",
    )
    em.flush()
    compressed_kv, kv_scales = outputs[0], outputs[1]
    rope_out = outputs[2] if len(outputs) > 2 else None
    read_geoms: list[PortFourLayerGeometry] = [
        PortFourLayerGeometry(PortName("kv_cache"), "input", make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=DTypeCode.INT4, pool_id=payload_pool, access_mode="read", storage_layout=qprof.kv_layout)),
        PortFourLayerGeometry(PortName("kv_scales"), "input", make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=scale_cols, dtype=DTypeCode.BF16, pool_id=scale_pool, access_mode="read")),
    ]
    if rope_out is not None:
        read_geoms.append(PortFourLayerGeometry(PortName("kr_cache"), "input", make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=rope_dim, dtype=rctx.act_dtype, pool_id=rope_pool, access_mode="read")))
    return CompressedCacheResult(compressed_kv, None, kv_scales, rope_out, tuple(read_geoms), (cache_rep,))


def _packed_kv_width(width: int, dtype: DTypeCode) -> int:
    """A5 stores payload and BF16 group scales in the same byte row."""
    fp8 = dtype == DTypeCode.FP8_E4M3
    group = _MQSMLA_WINDOW_GROUP if fp8 else _MQSMLA_COMPRESSED_GROUP
    if width <= 0 or width % group:
        raise ModelingError(f"mqsmla_cache_group_mismatch:{width}:{group}")
    return (width if fp8 else width // 2) + 2 * (width // group)


def _specialize_mqsmla_store_node(
    node: SsaOpSpec,
    *,
    store_dtype: DTypeCode,
    rows: int,
    kv_lora: int,
    act_dtype: DTypeCode,
    is_a5: bool,
    valid_rows: Slot[int] = EMPTY_SLOT,
) -> SsaOpSpec:
    if valid_rows.present:
        if not 0 <= valid_rows.value <= rows:
            raise ModelingError(f"mqsmla_cache_invalid_slot_count:{valid_rows.value}:{rows}")
        node = replace(node, execution=replace(
            node.execution, attention=replace(node.execution.attention, valid_store_rows=valid_rows),
        ))
    if is_a5 and store_dtype in {DTypeCode.FP8_E4M3, DTypeCode.INT4, DTypeCode.FP4_E2M1}:
        is_subbyte = store_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}
        cache_dt = DTypeCode.UINT8 if is_subbyte else store_dtype
        grp = _MQSMLA_WINDOW_GROUP if store_dtype == DTypeCode.FP8_E4M3 else _MQSMLA_COMPRESSED_GROUP
        row_b = _packed_kv_width(kv_lora, store_dtype)
        out_w = row_b if is_subbyte else kv_lora
        sym = SymbolName("KvCompressEpilogV2")
        out_g = TensorGeometry(PortName("output"), Slot.of(cache_dt), Slot.of((rows, out_w)))
        return replace(
            node, semantic_kind="kv_compress_epilog",
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
            ports=replace(node.ports, tensor_outputs=(out_g,)),
            quant=replace(node.quant, kv_cache_dtype=Slot.of(store_dtype), group_size=Slot.of(grp), scale_dtype=Slot.of(DTypeCode.BF16), output_dtype=Slot.of(cache_dt), output_format=Slot.of(parse_numeric_format(cache_dt.value))),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=EMPTY_SLOT), attention=replace(node.execution.attention, cache_epilog=Slot.of(sym), direct_cache_write=Slot.of(True)), memory=replace(node.execution.memory, cache_row_bytes=Slot.of(float(row_b)), single_read_single_write=Slot.of(True))),
        )
    if (not is_a5) or store_dtype in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.INT8}:
        use_a5_scatter = is_a5 and store_dtype != DTypeCode.INT8
        abi_s = cann_symbols.ScatterNdUpdate if use_a5_scatter else "_C_ascend.npu_scatter_nd_update_sk"
        kern_s = "ScatterNdUpdate" if use_a5_scatter else "ScatterNdUpdateSk"
        var_dt = DTypeCode.INT8 if store_dtype == DTypeCode.INT8 else act_dtype
        idx_dt = DTypeCode.INT64 if use_a5_scatter else DTypeCode.INT32
        cache_g = TensorGeometry(PortName("var"), Slot.of(var_dt), Slot.of((rows, kv_lora)))
        idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((rows, 2)))
        upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(node.data_deps[0])))
        nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
        sym = SymbolName(kern_s)
        return replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
            ports=replace(node.ports, tensor_inputs=(cache_g, idx_g, upd_g), tensor_outputs=(cache_g,)),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc))),
        )
    return node


def emit_shared_cache_imports(em: MlaPassEmitter) -> tuple[str, ...]:
    """Import the live PP payload once, before this stage starts using the cache.

    PPDependencyTransport receives T rows per plane, even when the slot
    mapping masks an unfinished group. ScatterNdUpdateSk views UINT8 as
    signed bytes, preserving every bit in the mixed-precision pages.
    """
    ctx, b = em.ctx, em.builder
    rctx = ctx.replica_ctx
    if ctx.stage <= 0 or ctx.layer_idx != sum(rctx.scenario.parallel.pp_layer_partition[:ctx.stage]):
        return ()
    boundary = shared_attention_boundary(rctx, ctx.layer_idx)
    ready: list[str] = []
    if boundary.topk:
        ready.extend((f"{ctx.prefix}.topk_transfer", f"{ctx.prefix}.topk_lengths_transfer"))
    for owner in boundary.candidates:
        # Import copies these two PP buffers into the stage's shared
        # candidate arrays before any consumer reads them.
        for name, shape in (
            ("candidates", (rctx.active_tokens, 1, rctx.model.layer_plans[owner].candidate_topk_blocks)),
            ("candidate_lengths", (rctx.active_tokens, 1)),
        ):
            value = b.input(name, shape, DTypeCode.INT32, producer=NodeId(f"{ctx.prefix}.{name}_transfer"))
            copied = b.vector_ssa(
                (VectorTermBinding("output", "indexed_move", "copy", ("source",), shape, DTypeCode.INT32),),
                ((PortName("source"), value),), family=OpFamilyId("copy"), name=f"{name}_import", capture=em.capture,
            )
            em.flush()
            ready.append(copied.producer)
    rows = rctx.active_tokens * rctx.scenario.parallel.pcp
    for owner in boundary.caches:
        layer = rctx.model.layer_plans[owner]
        valid = tuple(
            total // layer.compress_ratio - (total - q) // layer.compress_ratio
            for total, q in zip(rctx.seq_lens, rctx.q_lens, strict=True)
        )
        valid_rows = Slot.of(sum(valid))
        for plane in shared_cache_planes(rctx, owner):
            stem = f"{plane.name}_{owner}"
            long = plane.name == MlaPlane.LONG_KV.value
            pool_name = "mqsmla_compressed" if long else ("dsa_index" if plane.name == MlaPlane.INDEX_K.value else "dsa_index_scale")
            pool = BufferName(f"s{ctx.stage}.l{owner}.{pool_name}_pool")
            state = StateHandleId(f"{ctx.prefix}.{stem}_mirror")
            b.declare_state(state, "kv_latent" if long else "dsa_index", native_layer_id=Slot.of(owner))
            alias = b.advance_state_alias(state, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(pool))
            value = b.input(stem, (rows, plane.width), plane.wire_dtype, producer=NodeId(f"{ctx.prefix}.{stem}_transfer"))
            write = make_paged_kv_geom(
                seq_lens=valid, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=plane.width,
                dtype=plane.dtype, pool_id=pool, access_mode="write",
            )
            mirror = b.cache_store(
                value, cache_kind=Slot.of(plane.cache_kind), kv_layout="PA_BBND", output_dtype=Slot.of(plane.dtype),
                kv_plane_count=Slot.of(1), state_aliases=(alias,), name=f"{stem}_import", capture=em.capture,
                port_geometries=(PortFourLayerGeometry(PortName(plane.name), "inout", write),),
            )
            em.flush(customize=partial(
                _specialize_mqsmla_store_node, store_dtype=plane.wire_dtype, rows=rows, valid_rows=valid_rows,
                kv_lora=plane.width, act_dtype=plane.wire_dtype, is_a5=False,
            ))
            ready.append(mirror.producer)
        if layer.owns_candidate_blocks and resolve_effective_index_dtype(rctx) == DTypeCode.MXFP4:
            ready.append(fold_index_cache(em, rows, rctx.kernel_block_size, layer))
    return tuple(ready)


def _compress_long_kv(
    em: MlaPassEmitter, normed: TensorValue, qprof: MlaQuantProfile, *,
    kv_lora: int, rope_dim: int, compress_stream: str,
) -> tuple[TensorValue, TensorValue]:
    """Supply normalized rows to the indexer and rotary rows to the long-KV bank."""
    builder, cap_decl, ctx = em.builder, em.capture, em.ctx
    rctx, plan = ctx.replica_ctx, ctx.plan
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    head_dim = plan.head_dim or kv_lora
    comp_exp = max(1, plan.compressor_width)
    comp_dim = head_dim * comp_exp
    is_gated_ring = plan.compress_ratio > 1 and plan.compressor_kind == CompressorKind.GATED_RING
    if is_gated_ring:
        comp_in_fp32 = builder.native_vector(((PortName("x"), normed),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP32), name="compress_input_cast", stream=compress_stream, capture=cap_decl)[0]
        comp_v = builder.matmul(comp_in_fp32, weight_shape=(comp_dim, hidden), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name="compress_values", stream=compress_stream, capture=cap_decl)
    else:
        comp_in_fp32 = normed
        comp_v = builder.matmul(normed, weight_shape=(comp_dim, hidden), transpose_b=True, name="compress_values", stream=compress_stream, capture=cap_decl)
    em.flush()
    if plan.compress_ratio > 1:
        if is_gated_ring:
            comp_g = builder.matmul(comp_in_fp32, weight_shape=(comp_dim, hidden), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name="compress_gates", stream=compress_stream, capture=cap_decl)
        else:
            comp_g = builder.matmul(normed, weight_shape=(comp_dim, hidden), transpose_b=True, name="compress_gates", stream=compress_stream, capture=cap_decl)
        em.flush()
        conv_state_id = StateHandleId(f"{ctx.prefix}.conv")
        builder.declare_state(conv_state_id, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        conv_alias = builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.compressor_ring_pool")))
        pool_params = CompressionPoolParams(completed_rows=max(1, tokens // max(1, plan.compress_ratio)), ratio=plan.compress_ratio, width=head_dim, expansion=comp_exp, valid_rows=tokens)
        if is_gated_ring:
            pool_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(qprof.act_dtype), Slot.of((tokens, head_dim))),))
            comp_in = builder.native_vector(((PortName("values"), comp_v), (PortName("gates"), comp_g)), family=OpFamilyId("elementwise"), output_dtype=Slot.of(qprof.act_dtype), native_call=Slot.of(pool_call), name="compress_pool", stream=compress_stream, capture=cap_decl)[0]
            em.flush(customize=lambda node: specialize_compressor_pool_node(
                node, is_gated_ring=True, conv_alias=conv_alias, pool_params=pool_params, compress_ratio=plan.compress_ratio, tokens=tokens, act_dtype=qprof.act_dtype,
            ))
            ring_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((max(1, tokens), 2 * comp_dim))),))
            builder.native_vector(((PortName("values"), comp_v), (PortName("gates"), comp_g), (PortName("pooled"), comp_in)), family=OpFamilyId("cache_store"), output_dtype=Slot.of(DTypeCode.FP32), native_call=Slot.of(ring_call), name="compress_ring_cache_update", stream=compress_stream, capture=cap_decl)
            em.flush(customize=lambda node: specialize_compressor_ring_node(node, conv_alias))
        else:
            comp_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.Compressor),
                inputs=(TensorGeometry(PortName("kv"), Slot.of(qprof.act_dtype), Slot.of((tokens, comp_dim)), producer=Slot.of(NodeId(comp_v.producer))), TensorGeometry(PortName("score"), Slot.of(qprof.act_dtype), Slot.of((tokens, comp_dim)), producer=Slot.of(NodeId(comp_g.producer)))),
                outputs=(TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((tokens, head_dim))),), native_kinds=(cann_symbols.Compressor,),
            )
            comp_weight = compressor_norm_weight(em, "compress_norm", head_dim)
            comp_in = builder.native_vector(
                ((PortName("kv"), comp_v), (PortName("score"), comp_g), (PortName("norm_weight"), comp_weight)),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(qprof.act_dtype),
                native_call=Slot.of(comp_call), name="compress_pool", stream=compress_stream, capture=cap_decl,
            )[0]
            em.flush(customize=lambda node: specialize_compressor_pool_node(
                node, is_gated_ring=False, conv_alias=conv_alias, pool_params=pool_params, compress_ratio=plan.compress_ratio, tokens=tokens, act_dtype=qprof.act_dtype,
            ))
        comp_normed = (
            builder.norm(comp_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="compress_norm").normed
            if is_gated_ring else comp_in
        )
    else:
        comp_norm_in = builder.narrow(comp_v, axis=1, start=0, length=head_dim) if comp_v.layout.shape[-1] != head_dim else comp_v
        comp_normed = builder.norm(comp_norm_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="compress_norm").normed
    em.flush(customize=(lambda node: replace(node, stream=compress_stream)) if compress_stream else None)
    comp_ready = comp_normed
    fused_weighted_pool = plan.compress_ratio > 1 and not is_gated_ring
    if plan.mla_do_rope and rope_dim > 0 and not fused_weighted_pool:
        comp_ready = builder.native_vector(
            ((PortName("qk"), comp_normed),), family=OpFamilyId("rotary"), output_dtype=Slot.of(qprof.act_dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, head_dim))), name="compress_rotary", stream=compress_stream, capture=cap_decl,
        )[0]
        em.flush(customize=lambda node: specialize_partial_rotary_node(node, tokens=tokens, heads=1, head_dim=kv_lora, rope_dim=rope_dim, act_dtype=qprof.act_dtype))
    return comp_normed, comp_ready


def emit_mqsmla_dual_bank_cache(
    em: MlaPassEmitter,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    kv_c: TensorValue,
    qprof: MlaQuantProfile,
    kv_lora: int,
    rope_dim: int,
    effective_kv_lens: tuple[int, ...],
    kv_stream: str = "",
    compress_stream: str = "",
) -> CompressedCacheResult:
    """Emit the sliding window and bind the owned or imported compressed bank."""
    builder, cap_decl = em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    tokens = rctx.active_tokens
    is_a5 = rctx.scenario.stack_policy_bundle.quant_cache.supports_fp8_kv_and_compute
    has_gated_ring = any(lp.compressor_kind == CompressorKind.GATED_RING for lp in rctx.model.layer_plans)
    explicit_bf16_kv = is_set(rctx.scenario.spec.opt.kv_cache_dtype) and is_bf16(rctx.scenario.spec.opt.kv_cache_dtype)
    use_a5_mqsmla_dsl = bool(
        is_a5 and (not qprof.is_turboquant) and (not explicit_bf16_kv)
        and (qprof.is_fp8_block or qprof.is_mxfp8 or qprof.kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2} or (has_gated_ring and (qprof.is_dynamic_w8a8 or qprof.is_static_w8a8)))
    )
    win_dtype = DTypeCode.FP8_E4M3 if use_a5_mqsmla_dsl else (qprof.act_dtype if (qprof.is_turboquant and not is_a5) else qprof.kv_dtype)
    cmp_dtype = DTypeCode.INT4 if qprof.is_turboquant else (DTypeCode.FP4_E2M1 if use_a5_mqsmla_dsl else qprof.kv_dtype)

    if ctx.draft_window_version.present:
        win_state_id = StateHandleId(f"draft.s{ctx.stage}.l{ctx.layer_idx}.local_window_kv")
        win_pool = BufferName(f"draft.l{ctx.layer_idx}.mqsmla_window_pool")
    else:
        win_state_id = StateHandleId(f"{ctx.prefix}.local_window_kv")
        win_pool = BufferName(f"{ctx.prefix}.mqsmla_window_pool")
    builder.declare_state(win_state_id, "local_window_kv", initial_version=ctx.draft_window_version.value_or(0),
                          native_layer_id=Slot.of(ctx.layer_idx))
    win_alias = builder.advance_state_alias(win_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(win_pool))
    win_write = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=win_dtype, pool_id=win_pool, access_mode="write")
    win_rep = CacheRepresentation(region="window", dtype=win_dtype, group_size=Slot.of(_MQSMLA_WINDOW_GROUP) if win_dtype == DTypeCode.FP8_E4M3 else EMPTY_SLOT, packed_elements=Slot.of(1), scale_dtype=Slot.of(DTypeCode.BF16) if win_dtype == DTypeCode.FP8_E4M3 else EMPTY_SLOT)
    # The window publishes FP8 values. Its interleaved BF16 scales belong to
    # the physical row stride. Only the sub-byte long bank publishes bytes.
    win_payload = win_dtype if win_dtype in {DTypeCode.INT8, DTypeCode.FP8_E4M3} else qprof.act_dtype
    win_stored = builder.cache_store(
        kv_c, kind="cache_store", cache_format=Slot.of(win_rep), cache_kind=Slot.of("swa"), kv_plane_count=Slot.of(1),
        kv_layout="PA_BBND", output_dtype=Slot.of(win_payload),
        port_geometries=(PortFourLayerGeometry(PortName("ori_kv"), "inout", win_write),),
        state_aliases=(win_alias,), name="kv_cache_store", stream=kv_stream, capture=cap_decl,
    )
    em.flush(customize=lambda node: _specialize_mqsmla_store_node(node, store_dtype=win_dtype, rows=tokens, kv_lora=kv_lora, act_dtype=qprof.act_dtype, is_a5=is_a5))

    win_read_lens = tuple(min(s, plan.window) if plan.window > 0 else s for s in rctx.seq_lens)
    read_geoms: list[PortFourLayerGeometry] = [
        PortFourLayerGeometry(PortName("ori_kv"), "input", make_paged_kv_geom(seq_lens=win_read_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=win_dtype, pool_id=win_pool, access_mode="read")),
    ]
    reps: list[CacheRepresentation] = [win_rep]
    cmp_stored: TensorValue | None = None
    cmp_scale: TensorValue | None = None
    comp_normed_out: TensorValue | None = None
    has_conv_state = False
    dsa_tails: list[str] = [f"{ctx.prefix}.kv_cache_store"] if kv_stream else []

    if plan.compress_ratio > 0:
        is_4bit = cmp_dtype in {DTypeCode.FP4_E2M1, DTypeCode.INT4}
        cmp_rep = CacheRepresentation(
            region="compressed_kv", dtype=cmp_dtype,
            group_size=Slot.of(_MQSMLA_COMPRESSED_GROUP) if is_4bit else EMPTY_SLOT,
            packed_elements=Slot.of(2 if is_4bit else 1), scale_dtype=Slot.of(DTypeCode.BF16) if is_4bit else EMPTY_SLOT,
        )
    if plan.owns_long_kv and plan.compress_ratio > 0:
        comp_normed_out, comp_ready = _compress_long_kv(
            em, normed, qprof, kv_lora=kv_lora, rope_dim=rope_dim, compress_stream=compress_stream,
        )
        has_conv_state = plan.compress_ratio > 1
        cmp_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
        builder.declare_state(cmp_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        cmp_pool, cmp_scale_pool = BufferName(f"{ctx.prefix}.mqsmla_compressed_pool"), BufferName(f"{ctx.prefix}.mqsmla_compressed_scale_pool")
        cmp_alias = builder.advance_state_alias(cmp_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(cmp_pool))
        cmp_write_lens = tuple(
            total // plan.compress_ratio - (total - q) // plan.compress_ratio
            for total, q in zip(rctx.seq_lens, rctx.q_lens, strict=True)
        )
        scale_cols = max(1, ceil(kv_lora / _MQSMLA_COMPRESSED_GROUP))
        cmp_rows = comp_ready.layout.shape[0]
        cmp_write = make_paged_kv_geom(
            seq_lens=cmp_write_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
            head_dim=kv_lora, dtype=cmp_dtype, pool_id=cmp_pool, access_mode="write",
        )
        if cmp_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            cmp_stored = builder.cache_store(
                comp_ready, kind="cache_store", cache_kind=Slot.of("latent"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
                port_geometries=(PortFourLayerGeometry(PortName("cmp_kv"), "inout", cmp_write),),
                state_aliases=(cmp_alias,), name="compressed_cache_store", stream=compress_stream, capture=cap_decl,
            )
        elif use_a5_mqsmla_dsl:
            cmp_stored, = builder.cache_store_multi(
                comp_ready, kind="kv_compress", cache_format=Slot.of(cmp_rep), cache_kind=Slot.of("latent"),
                compressed_planes=(CompressedCachePlaneSpec(PortName("output"), DTypeCode.UINT8, (_packed_kv_width(kv_lora, cmp_dtype),)),),
                kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
                port_geometries=(PortFourLayerGeometry(PortName("cmp_kv"), "inout", cmp_write),),
                state_aliases=(cmp_alias,), name="compressed_cache_store", stream=compress_stream,
            )
        else:
            cmp_outs = builder.cache_store_multi(
                comp_ready, kind="kv_compress",
                compressed_planes=(CompressedCachePlaneSpec(port=PortName("cmp_kv"), dtype=cmp_dtype, trailing_dims=(1, kv_lora), scale_port=Slot.of(PortName("cmp_kv_scales")), scale_dtype=Slot.of(DTypeCode.BF16), scale_group_size=_MQSMLA_COMPRESSED_GROUP),),
                cache_format=Slot.of(cmp_rep), cache_kind=Slot.of("latent"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
                port_geometries=(
                    PortFourLayerGeometry(PortName("cmp_kv"), "inout", cmp_write),
                    PortFourLayerGeometry(PortName("cmp_kv_scales"), "output", make_paged_kv_geom(seq_lens=cmp_write_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=scale_cols, dtype=DTypeCode.BF16, pool_id=cmp_scale_pool, access_mode="write")),
                ),
                state_aliases=(cmp_alias,), name="compressed_cache_store", stream=compress_stream,
            )
            cmp_stored, cmp_scale = cmp_outs[0], cmp_outs[1]
        em.flush(customize=lambda node: _specialize_mqsmla_store_node(
            node, store_dtype=cmp_dtype, rows=cmp_rows, valid_rows=Slot.of(sum(cmp_write_lens)),
            kv_lora=kv_lora, act_dtype=qprof.act_dtype, is_a5=is_a5,
        ))
        if compress_stream:
            dsa_tails.append(f"{ctx.prefix}.compressed_cache_store")
    elif plan.compress_ratio > 0:
        owner = plan.kv_owner_layer_id
        if not 0 <= owner < plan.index:
            raise ModelingError(f"compressed_attention_owner_invalid:{plan.index}:{owner}")
        source_stage = owner_stage_for_layer(rctx, ctx.stage, owner)
        source = f"s{source_stage}.l{owner}.compressed_cache_store"
        cmp_pool = BufferName(f"s{ctx.stage}.l{owner}.mqsmla_compressed_pool")
        if source_stage != ctx.stage:
            start = sum(rctx.scenario.parallel.pp_layer_partition[:ctx.stage])
            source = f"s{ctx.stage}.l{start}.long_kv_{owner}_import"
        packed = cmp_dtype == DTypeCode.FP4_E2M1
        width = _packed_kv_width(kv_lora, cmp_dtype) if packed else kv_lora
        cmp_stored = builder.input("cmp_kv", (tokens, width), DTypeCode.UINT8 if packed else cmp_dtype,
                                   producer=NodeId(source), port=PortName("output"))
    if plan.compress_ratio > 0:
        cmp_read_lens = tuple(max(0, eff - win) for eff, win in zip(effective_kv_lens, win_read_lens, strict=True))
        read_geoms.append(PortFourLayerGeometry(PortName("cmp_kv"), "input", make_paged_kv_geom(seq_lens=cmp_read_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_lora, dtype=cmp_dtype, pool_id=cmp_pool, access_mode="read")))
        reps.append(cmp_rep)

    return CompressedCacheResult(
        win_stored, cmp_stored, cmp_scale, None, tuple(read_geoms), tuple(reps),
        comp_normed_out, has_conv_state, win_dtype, cmp_dtype, dsa_tail_ids=tuple(dsa_tails),
    )
