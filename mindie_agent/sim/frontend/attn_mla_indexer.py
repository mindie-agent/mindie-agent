# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""DSA query and key projection, selection and distributed candidate merging.

[Role] Emit the sparse indexer and key-pool branches. Re-export shared MLA
  projection and cache contracts for the attention capsule.
[Invariants] Use declared ownership and preserve per-request causal spans.
[Timeouts & Locks] Pure in-memory SSA emission.
[Side-Effect Policy] Append to caller-owned builders and explain accumulators.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import islice
from math import ceil, log2, sqrt
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import (
    PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
)
from mindie_agent.sim.catalog.cache import candidate_valid_rows
from mindie_agent.sim.catalog.context_parallel import dcp_indexer_sharded
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.conservation import DSA_INDEX_CARRY
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    CandidateMergeParams,
    CandidateMergeRoute,
    CompressionPoolParams,
    PoolIndexerParams,
    QuantIndexerV2Reduction,
    SparseIndexerKernelSpec,
    visible_index_pairs,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    KvPortGeometry,
    OpQuantContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    CastConversionSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RotaryPositionalSemantics,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import (
    FourLayerTensorGeometry,
    dense_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.params import CompressedCachePlaneSpec
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaOpSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerCacheKind, MlaVariant
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .attn_mla_cache import (
    CUBE_TILE_ALIGN,
    DSA_INDEXER_AUX_STREAM,
    MX_FOLD_ROWS,
    MX_INDEX_ABI,
    MX_INDEX_CACHE,
    MX_INDEX_DIM,
    MX_INDEX_GROUP,
    MX_INDEX_ROW_BYTES,
    MX_INDEX_SCALES,
    CompressedCacheResult,
    MlaFaQuantMode,
    MlaKvLayout,
    MlaPassEmitter,
    MlaPrologMode,
    MlaQuantProfile,
    attach_control_edges,
    build_mla_prolog_port_geometries,
    build_mlapo_native_call_4d,
    compressor_norm_weight,
    emit_mqsmla_dual_bank_cache,
    emit_shared_cache_imports,
    emit_turboquant_multi_plane_cache,
    fold_index_cache,
    is_mqsmla_plan,
    is_sparse_mla_plan,
    make_paged_kv_geom,
    owner_stage_for_layer,
    prolog_cache_mode,
    prolog_native_symbol,
    prolog_query_quant_mode,
    resolve_effective_index_dtype,
    resolve_effective_kv_lens,
    resolve_mla_linear_quant_profile,
    resolve_mla_prolog_mode,
    resolve_mla_quant_profile,
    specialize_compressor_pool_node,
    specialize_compressor_ring_node,
    specialize_partial_rotary_node,
    specialize_quant_act_node,
    specialize_quant_gemm_node,
    use_explicit_quant_gemm,
    uses_fused_sparse_projections,
    validate_mla_ngp_contracts,
)
from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    tensor_bytes,
)
from .modes import CompressorKind, ExecutionRole, IndexInput, OpKind, Scope
from .spmd_cp import (
    SHARDED_FUSED_SORT_TOPK,
    sharded_candidate_allgather_tiles,
    sharded_fused_sort_eligible,
    sharded_indexer_tile_rows,
)

_DCP_INDICES: Final = PortName("output")
_DCP_SCORES: Final = PortName("candidate_scores")
_INDEXER_AIC_PRECISION_MAP: Final[MappingProxyType[DTypeCode, ComputePrecision]] = MappingProxyType({
    DTypeCode.BF16: "bf16", DTypeCode.FP16: "fp16", DTypeCode.FP32: "fp32", DTypeCode.INT8: "int8",
    DTypeCode.INT4: "int4", DTypeCode.FP8_E4M3: "fp8_e4m3", DTypeCode.FP8_E5M2: "fp8_e5m2",
    DTypeCode.HIFLOAT8: "hifloat8", DTypeCode.MXFP8: "mxfp8", DTypeCode.MXFP4: "mxfp4", DTypeCode.FP4_E2M1: "fp4_e2m1",
})


@dataclass(frozen=True, slots=True)
class IndexerBuildResult:
    """Outputs and 4-layer geometry metadata produced by the DSA indexer subgraph."""

    topk_indices: TensorValue | None
    effective_kv_lens: tuple[int, ...]
    is_dcp_sharded: bool
    index_pool_blocks: int
    index_block_size: int
    shared_read_geometries: tuple[PortFourLayerGeometry, ...] = ()
    shared_topk_read_bytes: float = 0.0
    dsa_weight_tail_id: str | None = None
    topk_lengths: Slot[TensorValue] = EMPTY_SLOT


def _emit_sharded_vector(
    em: MlaPassEmitter,
    *,
    name: str,
    family: OpFamilyId,
    kernel: str,
    inputs: tuple[tuple[PortName, TensorValue], ...],
    primary: TensorGeometry,
    extra_outputs: tuple[TensorGeometry, ...] = (),
    native_kinds: tuple[str, ...] = (),
    fused_sort: bool = False,
    merge_params: Slot[CandidateMergeParams] = EMPTY_SLOT,
    control_deps: tuple[str, ...] = (),
) -> tuple[TensorValue, ...]:
    """Declare each candidate tensor once, before SSA creates its uses."""
    call = NativeCallDeclaration(outputs=(primary, *extra_outputs), native_kinds=(kernel,))
    values = em.builder.native_vector(
        inputs, family=family, native_call=Slot.of(call), accepts_strided=True,
        name=name, capture=em.capture,
    )

    def _finish(node: SsaOpSpec) -> SsaOpSpec:
        lowering = replace(node.execution.lowering, kernel=Slot.of(SymbolName(kernel)))
        if native_kinds:
            lowering = replace(lowering, native_kinds=tuple(SymbolName(k) for k in native_kinds))
        execution = replace(
            node.execution, lowering=lowering,
            attention=replace(node.execution.attention, sharded_fused_sort=Slot.of(fused_sort)),
        )
        if merge_params.present:
            execution = replace(execution, kernels=Slot.of(KernelExecutionDeclarations(candidate_merge=merge_params)))
        quant = node.quant
        if family == OpFamilyId("cast"):
            ((_, source),) = inputs
            quant = OpQuantContract(input_dtype=Slot.of(source.dtype), output_dtype=primary.dtype)
        ports = replace(node.ports, primary_output=Slot.of(primary.port), output_count=Slot.of(len(values)))
        return attach_control_edges(replace(node, ports=ports, quant=quant, execution=execution), control_deps)

    em.flush(customize=_finish)
    return values


def _specialize_indexer_node(
    node: SsaOpSpec,
    *,
    tokens: int,
    index_heads: int,
    index_dim: int,
    index_topk: int,
    is_quant_indexer: bool,
    use_complete_qli_v2: bool,
    is_dcp_sharded: bool,
    idx_read_geom: FourLayerTensorGeometry,
) -> SsaOpSpec:
    """Attach LightningIndexer / QuantLightningIndexerV2 ABI and read geometry on emission."""
    updated = node
    if is_dcp_sharded:
        outputs = tuple(
            replace(g, storage_bytes=Slot.of(tensor_bytes(g.shape.value, g.dtype.value))) if g.port == _DCP_SCORES else g
            for g in node.ports.tensor_outputs
        )
        ports = replace(node.ports, primary_output=Slot.of(outputs[0].port), tensor_outputs=outputs, output_count=Slot.of(len(outputs)))
        updated = replace(node, ports=ports)
        if is_quant_indexer:
            qli_sym = SymbolName(cann_symbols.QuantLightningIndexerV2)
            native_inputs = ports.tensor_inputs
            if node.quant.kv_cache_dtype.value == DTypeCode.FP8_E4M3:
                # FP8 DCP uses the installed vLLM-Ascend V2 caller. Its cache
                # row carries the FP32 scale immediately after the key.
                qli_sym = SymbolName("VllmAscendQuantLightningIndexerV2")
                native_inputs = tuple(
                    replace(g, shape=Slot.of((tokens, index_dim + 4)), layout=EMPTY_SLOT)
                    if g.port == PortName("k") else g for g in native_inputs
                )
            native_call = NativeCallDeclaration(
                abi_id=Slot.of(qli_sym.value), inputs=native_inputs, outputs=outputs, native_kinds=(qli_sym.value,),
            )
            lowering = replace(node.execution.lowering, native_kind=Slot.of(qli_sym), native_implementation=Slot.of(native_call))
            updated = replace(
                updated, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(qli_sym)),
                execution=replace(node.execution, lowering=lowering),
            )
    elif use_complete_qli_v2:
        qli_v2_sym = SymbolName("VllmAscendQuantLightningIndexerV2")
        out_sh = (tokens, 1, index_topk)
        q_g = TensorGeometry(PortName("q"), Slot.of(DTypeCode.INT8), Slot.of((tokens, index_heads, index_dim)))
        k_g = TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, index_dim)))
        w_g = TensorGeometry(PortName("w"), Slot.of(DTypeCode.FP16), Slot.of((tokens, index_heads)))
        qs_g = TensorGeometry(PortName("q_descale"), Slot.of(DTypeCode.FP16), Slot.of((tokens, index_heads, 1)))
        ks_g = TensorGeometry(PortName("k_descale"), Slot.of(DTypeCode.FP16), Slot.of((tokens, 1, 1)))
        idx_g = TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of(out_sh))
        val_g = TensorGeometry(PortName("sparse_values"), Slot.of(DTypeCode.FP32), Slot.of(out_sh))
        v2_nc = NativeCallDeclaration(
            abi_id=Slot.of("VllmAscendQuantLightningIndexerV2"),
            inputs=(q_g, k_g, w_g, qs_g, ks_g),
            outputs=(idx_g, val_g),
            native_kinds=("VllmAscendQuantLightningIndexerV2",),
        )
        v2_outs = (
            TensorSpec("sparse_indices", out_sh, DTypeCode.INT32, tokens * index_topk * 4),
            TensorSpec("sparse_values", out_sh, DTypeCode.FP32, tokens * index_topk * 4),
        )
        updated = replace(
            updated,
            logical_outputs=v2_outs,
            logical_attrs=replace(updated.logical_attrs, native_kind=Slot.of(qli_v2_sym)),
            ports=replace(updated.ports, primary_output=Slot.of(PortName("sparse_indices")), tensor_inputs=(q_g, k_g, w_g, qs_g, ks_g), tensor_outputs=(idx_g, val_g)),
            execution=replace(
                updated.execution,
                lowering=replace(updated.execution.lowering, native_kind=Slot.of(qli_v2_sym), kernel=Slot.of(qli_v2_sym), native_implementation=Slot.of(v2_nc)),
            ),
        )
    elif is_quant_indexer:
        qli_sym = SymbolName(cann_symbols.QuantLightningIndexerV2)
        updated = replace(
            updated,
            logical_attrs=replace(updated.logical_attrs, native_kind=Slot.of(qli_sym)),
            execution=replace(updated.execution, lowering=replace(updated.execution.lowering, native_kind=Slot.of(qli_sym))),
        )
    else:
        idx_shape_3d = (tokens, 1, index_topk)
        new_outs_3d = tuple(replace(spec, shape=idx_shape_3d) if i == 0 else spec for i, spec in enumerate(updated.logical_outputs))
        idx_out_g = TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(idx_shape_3d))
        updated = replace(updated, logical_outputs=new_outs_3d, ports=replace(updated.ports, tensor_outputs=(idx_out_g,)))

    read_geom = PortFourLayerGeometry(PortName("index_cache"), "input", idx_read_geom)
    return replace(updated, port_geometries=(*updated.port_geometries, read_geom))


def _emit_dsa_index_q_matmul(
    em: MlaPassEmitter,
    idx_q_in: TensorValue,
    *,
    index_heads: int,
    index_dim: int,
    idx_q_width: int,
    act_dtype: DTypeCode,
    qprof: MlaQuantProfile,
    stream: str,
) -> TensorValue:
    builder, cap_decl = em.builder, em.capture
    idx_q_quant_in = idx_q_in.dtype != act_dtype
    out = builder.matmul(
        idx_q_in, weight_shape=(index_heads * index_dim, idx_q_width), transpose_b=True,
        weight_dtype=Slot.of(idx_q_in.dtype) if idx_q_quant_in else EMPTY_SLOT,
        compute_dtype=Slot.of(idx_q_in.dtype) if idx_q_quant_in else EMPTY_SLOT,
        output_dtype=Slot.of(act_dtype) if idx_q_quant_in else EMPTY_SLOT,
        name="index_q", stream=stream, capture=cap_decl,
    )
    target_id = f"{em.ctx.prefix}.index_q"
    em.flush(customize=lambda node: (
        specialize_quant_gemm_node(
            node, qprof, activation=idx_q_in,
            linear_role=Slot.of(OpFamilyId("indexer.wq")),
        )
        if node.op_id == target_id else node
    ))
    return out


def _keypool_vec_port(p_name: str, dt: DTypeCode, sh: tuple[int, ...]) -> TensorPortContract:
    nb = tensor_bytes(sh, dt)
    return TensorPortContract(port_name=p_name, dtype=dt, storage_format="ND", logical_shape=sh, physical_shape=sh, payload_bytes=nb, physical_bytes=nb)


def _keypool_view(em: MlaPassEmitter, name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorValue:
    """Expose an existing metadata or tail-cache allocation without a kernel launch."""
    value, = em.builder.native_vector(
        (), family=OpFamilyId("view"), name=f"{name}_view", capture=em.capture,
        native_call=Slot.of(NativeCallDeclaration(
            outputs=(TensorGeometry(PortName(name), Slot.of(dtype), Slot.of(shape)),),
        )),
    )
    port = PortName(name)
    em.flush(customize=lambda node: replace(
        node, ports=replace(
            node.ports, primary_output=Slot.of(port), tensor_outputs=(), materialization=Slot.of("view"),
            materialized=Slot.of(True), source_input=Slot.of(port),
        ),
        quant=replace(node.quant, quantization_scope=Slot.of("none" if dtype in {DTypeCode.INT32, DTypeCode.INT64} else "dense")),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, launch_count=Slot.of(0))),
    ))
    return value


def _emit_dsa_keypool_extract(
    em: MlaPassEmitter, *, normed: TensorValue, tokens: int, hidden: int,
    pool: int, batch: int, cap_rows: int, index_dim: int, state_prefix: str, version: int,
) -> TensorValue:
    """Emit recurrent ring state gather and KeyPool extraction kernel."""
    builder, ctx, cap_decl = em.builder, em.ctx, em.capture
    cid = StateHandleId(f"{state_prefix}.conv")
    builder.declare_state(cid, "conv", initial_version=version, native_layer_id=Slot.of(ctx.layer_idx))
    pool_alias = builder.advance_state_alias(cid, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{state_prefix}.index_pool_tail")))
    # Each live tail ring retains one open pool plus the speculative lookahead.
    # The larger temporary CANN state allocation is not the source of the gather.
    gather_shape = (batch, pool, 2 * index_dim)
    state_shape = (batch, pool + ctx.replica_ctx.scenario.speculation.proposal_tokens, 2 * index_dim)
    # prepare_keypool_state selects whole history rows into state[1:n+1].
    index_shape = (batch * pool,)
    history = _keypool_view(em, "tail_cache", state_shape, DTypeCode.FP32)
    slots = _keypool_view(em, "history_indices", index_shape, DTypeCode.INT64)
    gather_sem = VectorSemantics(
        inputs=((PortName("self"), _keypool_vec_port("self", DTypeCode.FP32, state_shape)), (PortName("index"), _keypool_vec_port("index", DTypeCode.INT64, index_shape))),
        terms=(VectorTermBinding("out", "indexed_move", "gather", ("self", "index"), gather_shape, DTypeCode.FP32),),
        outputs=((PortName("out"), _keypool_vec_port("out", DTypeCode.FP32, gather_shape)),),
        independent_rows=0,
    )
    gather_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape)),))
    kp_state_gather = builder.native_vector(
        ((PortName("self"), history), (PortName("index"), slots)), family=OpFamilyId("copy"), output_dtype=Slot.of(DTypeCode.FP32),
        native_call=Slot.of(gather_call), name="cann_keypool_state_gather", capture=cap_decl,
    )[0]
    g_in = (TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(state_shape)), TensorGeometry(PortName("index"), Slot.of(DTypeCode.INT64), Slot.of(index_shape)))
    g_out = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape)),)
    em.flush(customize=lambda node: replace(
        node, semantic_kind="tensor_select", semantics=Slot.of(gather_sem),
        ports=replace(node.ports, tensor_inputs=g_in, tensor_outputs=g_out),
        execution=replace(
            node.execution,
            kernels=Slot.of(replace(node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(), state_shape=Slot.of(state_shape))),
            lowering=replace(node.execution.lowering, native_call=EMPTY_SLOT, native_implementation=EMPTY_SLOT),
        ),
    ))
    kp_call = NativeCallDeclaration(
        abi_id=Slot.of("KeyPool"), native_kinds=("KeyPool",),
        inputs=(
            TensorGeometry(PortName("hidden"), Slot.of(DTypeCode.BF16), Slot.of((tokens, hidden)), producer=Slot.of(NodeId(normed.producer))),
            TensorGeometry(PortName("state"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape), producer=Slot.of(NodeId(kp_state_gather.producer))),
        ),
        outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((cap_rows, index_dim))),),
    )
    kp_out = builder.native_vector(
        ((PortName("hidden"), normed), (PortName("state"), kp_state_gather)),
        family=OpFamilyId("key_pool"), output_dtype=Slot.of(DTypeCode.BF16),
        native_call=Slot.of(kp_call), name="cann_key_pool", capture=cap_decl,
    )[0]
    kp_sym = SymbolName("KeyPool")
    em.flush(customize=lambda node: replace(
        node, state_aliases=(pool_alias,),
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(kp_sym)),
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering, native_kind=Slot.of(kp_sym), kernel=Slot.of(kp_sym),
                native_call=node.execution.lowering.native_implementation if node.execution.lowering.native_implementation.present else node.execution.lowering.native_call,
                native_implementation=EMPTY_SLOT,
            ),
        ),
    ))
    return kp_out


def _emit_keypool_head_weights(
    em: MlaPassEmitter, normed: TensorValue, *, eff_idx_dt: DTypeCode, index_heads: int, weight_stream: str,
) -> TensorValue:
    """Both pinned KPool callers project hidden.float() onto resident FP32 head weights."""
    builder, ctx, cap_decl = em.builder, em.ctx, em.capture
    rctx = ctx.replica_ctx
    tokens, hidden = normed.layout.shape
    idx_weights = builder.matmul(
        normed, weight_shape=(index_heads, hidden), transpose_b=True,
        weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32),
        output_dtype=Slot.of(DTypeCode.FP32), name="index_weights", stream=weight_stream, capture=cap_decl,
    )

    def _spec_fp32_weights(node: SsaOpSpec) -> SsaOpSpec:
        dep_port = node.input_producers[0][2] if node.input_producers else "output"
        formal_port = "norm"
        w_real = AffinePortRealization(formal_port, required_dtype=DTypeCode.FP32, accepts_strided=False, operand_port="" if dep_port == formal_port else dep_port)
        return replace(
            node, ports=replace(node.ports, affine_realizations=(w_real,)),
            quant=replace(node.quant, input_dtype=Slot.of(DTypeCode.FP32), output_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32)),
        )

    em.flush(customize=_spec_fp32_weights)
    fp32_w_target = (
        DTypeCode.FP16 if eff_idx_dt == DTypeCode.INT8
        else (eff_idx_dt if eff_idx_dt in {DTypeCode.BF16, DTypeCode.FP16} else rctx.act_dtype)
    )
    scale_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Mul),
        outputs=(TensorGeometry(PortName("y"), Slot.of(fp32_w_target), Slot.of((tokens, index_heads))),),
        native_kinds=("Mul",),
    )
    idx_weights = builder.native_vector(
        ((PortName("x"), idx_weights),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(fp32_w_target), native_call=Slot.of(scale_call),
        name="index_weights_scale", stream=weight_stream, capture=cap_decl,
    )[0]
    sc_real = AffinePortRealization("output", required_dtype=fp32_w_target, accepts_strided=False)
    mul_slot = Slot.of(SymbolName("Mul"))
    em.flush(customize=lambda node: replace(
        node, logical_attrs=replace(node.logical_attrs, native_kind=mul_slot),
        ports=replace(
            node.ports,
            tensor_inputs=tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port, dtype=Slot.of(fp32_w_target)) for t in node.ports.tensor_inputs),
            affine_realizations=(sc_real,),
        ),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=mul_slot)),
    ))
    return idx_weights


def _emit_keypool_cache_write(
    em: MlaPassEmitter, *, kp_out: TensorValue, eff_idx_dt: DTypeCode, pool: int, cap_rows: int,
    index_dim: int, index_pool_blocks: int, kernel_block: int, state_prefix: str, version: int,
) -> tuple[TensorValue, BufferName]:
    """Refresh the K path even for autoregressive requests reusing a previous selection."""
    builder, ctx, cap_decl = em.builder, em.ctx, em.capture
    rctx = ctx.replica_ctx
    dsa_state_id = StateHandleId(f"{state_prefix}.dsa_index")
    builder.declare_state(dsa_state_id, "dsa_index", initial_version=version, native_layer_id=Slot.of(ctx.layer_idx))
    idx_pool_id = BufferName(f"{state_prefix}.dsa_index_pool")
    dsa_alias = builder.advance_state_alias(dsa_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_id))
    idx_write_geom = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=idx_pool_id, access_mode="write")
    kp_cached = builder.cache_store(
        kp_out, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1),
        kv_layout="PA_BBND", output_dtype=Slot.of(eff_idx_dt),
        port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
        state_aliases=(dsa_alias,), name="cann_keypool_cache_write", capture=cap_decl,
    )
    cw_sym = SymbolName("_write_keypool_caches_kernel")

    def _spec_kp_cache_write(node: SsaOpSpec) -> SsaOpSpec:
        kp_in = (
            TensorGeometry(PortName("keys"), Slot.of(DTypeCode.BF16), Slot.of((cap_rows, index_dim)), producer=Slot.of(NodeId(node.data_deps[0]))),
            TensorGeometry(PortName("slots"), Slot.of(DTypeCode.INT32), Slot.of((cap_rows,))),
        )
        pooled_g = TensorGeometry(PortName("pooled_cache"), Slot.of(eff_idx_dt), Slot.of((cap_rows, index_dim)))
        key_g = TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.BF16), Slot.of((max(1, len(rctx.views)) * pool, index_dim)))
        nc = NativeCallDeclaration(abi_id=Slot.of("_write_keypool_caches_kernel"), native_kinds=("_write_keypool_caches_kernel",), inputs=kp_in, outputs=(key_g,))
        return replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(cw_sym)),
            ports=replace(node.ports, tensor_inputs=kp_in, tensor_outputs=(pooled_g, key_g)),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(cw_sym), native_implementation=Slot.of(nc))),
        )

    em.flush(customize=_spec_kp_cache_write)
    return kp_cached, idx_pool_id


def _emit_dsa_keypool_topk(
    em: MlaPassEmitter, *, idx_q: TensorValue, idx_weights: TensorValue, kp_cached: TensorValue,
    idx_pool_id: BufferName, eff_idx_dt: DTypeCode, tokens: int, pool: int, batch: int,
    index_heads: int, index_dim: int, index_topk: int, index_pool_blocks: int,
    allocator_block: int, kernel_block: int, scan_lens: tuple[int, ...], idx_spans: tuple[tuple[int, int], ...],
) -> tuple[TensorValue, int]:
    """Emit KeyPool nonempty input preparation and PoolKeyIndexer top-k kernel."""
    builder, ctx, cap_decl = em.builder, em.ctx, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    native_rows, pool_topk, index_cols = tokens + 1, max(1, index_topk // pool), index_topk + max(1, pool) - 1
    wave_rows = min(32, native_rows)
    n_waves = max(1, ceil(native_rows / max(1, wave_rows)))
    wave_scanned = [0 for _ in range(n_waves)]
    row_cursor = 0
    for view in rctx.views:
        if view.padding or int(view.q_len) <= 0:
            continue
        for offset in range(int(view.q_len)):
            visible = int(view.kv_len) if plan.noncausal_attention else int(view.context) + offset + 1
            wave_scanned[min(n_waves - 1, row_cursor // max(1, wave_rows))] += max(0, visible // max(1, pool))
            row_cursor += 1
    scanned_by_wave = tuple(max(1, sc) if (i == 0 and sum(wave_scanned) == 0) else sc for i, sc in enumerate(wave_scanned))
    max_visible_pools = max((max(0, s // max(1, pool)) for s in scan_lens), default=0)
    pool_params = PoolIndexerParams(
        physical_rows=native_rows, wave_rows=wave_rows, scanned_pools_by_wave=scanned_by_wave,
        sparse_count=pool_topk, sort_selected=max_visible_pools > pool_topk,
        index_columns=index_cols, return_values=False,
    )
    kp_idx_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(idx_spans) + 1, query_tokens=native_rows,
        scanned_rows=max(1, max_visible_pools), index_heads=index_heads, index_dim=index_dim,
        page_size=kernel_block, manager_block_size=allocator_block, topk_items=index_topk,
        fused_topk=True, causal=not plan.noncausal_attention, compress_ratio=pool,
        request_spans=(*idx_spans, (1, 0)), query_dtype=eff_idx_dt, cache_dtype=eff_idx_dt,
        head_weight_dtype=DTypeCode.FP16 if eff_idx_dt == DTypeCode.INT8 else rctx.act_dtype,
        output_dtype=DTypeCode.INT32, pool_indexer=Slot.of(pool_params),
    )
    prep_shape, req_shape = (native_rows, index_heads, index_dim), (batch + 1,)
    query_shape, weights_shape = (tokens, index_heads, index_dim), (tokens, index_heads)
    padded_weights = (native_rows, index_heads)
    w_dtype = idx_weights.dtype
    q_rows = builder.reshape(idx_q, query_shape)
    prep_sem = VectorSemantics(
        inputs=(
            (PortName("query"), _keypool_vec_port("query", eff_idx_dt, query_shape)),
            (PortName("weights"), _keypool_vec_port("weights", w_dtype, weights_shape)),
            (PortName("raw_lengths"), _keypool_vec_port("raw_lengths", DTypeCode.INT32, req_shape)),
            (PortName("raw_positions"), _keypool_vec_port("raw_positions", DTypeCode.INT32, req_shape)),
        ),
        terms=(
            VectorTermBinding("zero_query", "fill", "constant", (0,), (1, index_heads, index_dim), eff_idx_dt),
            VectorTermBinding("output", "indexed_move", "pad", ("query", "zero_query"), query_shape, eff_idx_dt, result_shape=Slot.of(prep_shape)),
            VectorTermBinding("zero_weights", "fill", "constant", (0,), (1, index_heads), w_dtype),
            VectorTermBinding("padded_weights", "indexed_move", "pad", ("weights", "zero_weights"), weights_shape, w_dtype, result_shape=Slot.of(padded_weights)),
            VectorTermBinding("has_tokens", "compare", "gt", ("raw_lengths", 0), req_shape, DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL)),
            VectorTermBinding("nonempty_indices", "select", "where", ("has_tokens", "raw_positions", 0), req_shape, DTypeCode.INT32),
        ),
        outputs=(
            (PortName("output"), _keypool_vec_port("output", eff_idx_dt, prep_shape)),
            (PortName("padded_weights"), _keypool_vec_port("padded_weights", w_dtype, padded_weights)),
            (PortName("nonempty_indices"), _keypool_vec_port("nonempty_indices", DTypeCode.INT32, req_shape)),
        ),
        independent_rows=0,
    )
    prep_call = NativeCallDeclaration(
        outputs=(
            TensorGeometry(PortName("output"), Slot.of(eff_idx_dt), Slot.of(prep_shape)),
            TensorGeometry(PortName("padded_weights"), Slot.of(w_dtype), Slot.of(padded_weights)),
        ),
        native_kinds=("_prepare_nonempty_keypool_inputs_kernel",),
    )
    kp_prep, kp_weights = builder.native_vector(
        ((PortName("query"), q_rows), (PortName("weights"), idx_weights)), family=OpFamilyId("elementwise"),
        native_call=Slot.of(prep_call),
        name="cann_keypool_nonempty_inputs", capture=cap_decl,
    )
    prep_sym, prep_reqs = SymbolName("_prepare_nonempty_keypool_inputs_kernel"), max(1, len(rctx.views)) + 1
    prep_nc = NativeCallDeclaration(
        abi_id=Slot.of("_prepare_nonempty_keypool_inputs_kernel"), native_kinds=("_prepare_nonempty_keypool_inputs_kernel",),
        inputs=(TensorGeometry(PortName("raw_lengths"), Slot.of(DTypeCode.INT32), Slot.of((prep_reqs,))), TensorGeometry(PortName("raw_positions"), Slot.of(DTypeCode.INT32), Slot.of((prep_reqs,)))),
        outputs=(TensorGeometry(PortName("nonempty_indices"), Slot.of(DTypeCode.INT32), Slot.of((prep_reqs,))),),
    )
    em.flush(customize=lambda node: replace(
        node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(prep_sym)), semantics=Slot.of(prep_sem),
        execution=replace(
            node.execution,
            lowering=replace(node.execution.lowering, native_kind=Slot.of(prep_sym), kernel=Slot.of(prep_sym), native_call=Slot.of(prep_nc), native_implementation=EMPTY_SLOT),
            kernels=Slot.of(replace(node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(), native_requests=Slot.of(prep_reqs), active_sequences=Slot.of(prep_reqs - 1))),
        ),
    ))
    idx_read_geom = make_paged_kv_geom(seq_lens=scan_lens, num_blocks=index_pool_blocks, block_size=kernel_block, head_dim=index_dim, dtype=eff_idx_dt, pool_id=idx_pool_id, access_mode="read")
    kp_topk = builder.sparse_indexer(
        kp_prep, kp_cached, kind="indexer", spec=kp_idx_spec, name="cann_pool_key_indexer",
        extra_inputs=((PortName("weights"), kp_weights),), accepts_strided=True, capture=cap_decl,
    )
    pk_sym = SymbolName("PoolKeyIndexer")

    def _spec_pool_indexer(node: SsaOpSpec) -> SsaOpSpec:
        kdecl = replace(node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(), score_dtype=Slot.of(eff_idx_dt), active_sequences=Slot.of(len(idx_spans)))
        q_g = TensorGeometry(PortName("query"), Slot.of(eff_idx_dt), Slot.of((native_rows, index_heads, index_dim)), producer=Slot.of(NodeId(node.data_deps[0])))
        k_g = TensorGeometry(PortName("key"), Slot.of(eff_idx_dt), Slot.of((native_rows, index_dim)), producer=Slot.of(NodeId(node.data_deps[1])))
        w_g = TensorGeometry(
            PortName("weights"), Slot.of(w_dtype), Slot.of(padded_weights),
            producer=Slot.of(NodeId(kp_weights.producer)),
            producer_port=Slot.of(PortName(str(kp_weights.output))),
        )
        if eff_idx_dt in {DTypeCode.INT8, DTypeCode.FP8_E4M3}:
            desc_dt = DTypeCode.FP16 if eff_idx_dt == DTypeCode.INT8 else DTypeCode.FP32
            idx_in: tuple[TensorGeometry, ...] = (q_g, k_g, w_g, TensorGeometry(PortName("q_descale"), Slot.of(desc_dt), Slot.of((native_rows, index_heads))), TensorGeometry(PortName("k_descale"), Slot.of(desc_dt), Slot.of((native_rows,))))
            kp_out = (TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((native_rows, index_cols))),)
            nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.PoolKeyIndexer), native_kinds=("PoolKeyIndexer",), inputs=idx_in, outputs=kp_out)
            low = replace(node.execution.lowering, native_kind=Slot.of(pk_sym), kernel=Slot.of(pk_sym), native_call=Slot.of(nc), native_implementation=Slot.of(nc))
        else:
            idx_in = (q_g, k_g, w_g)
            kp_out = (TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((native_rows, index_cols))),)
            nc = NativeCallDeclaration(abi_id=Slot.of("PoolKeyIndexer"), native_kinds=("PoolKeyIndexer",), inputs=idx_in, outputs=kp_out)
            low = replace(node.execution.lowering, native_kind=Slot.of(pk_sym), kernel=Slot.of(pk_sym), native_call=Slot.of(nc))
        kp_l_outs = (TensorSpec(node.logical_outputs[0].name, (native_rows, index_cols), DTypeCode.INT32, native_rows * index_cols * 4),)
        return replace(
            node, logical_outputs=kp_l_outs, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pk_sym)),
            ports=replace(node.ports, tensor_inputs=idx_in, tensor_outputs=kp_out),
            port_geometries=(*node.port_geometries, PortFourLayerGeometry(PortName("index_cache"), "input", idx_read_geom)),
            execution=replace(node.execution, lowering=low, kernels=Slot.of(kdecl)),
        )

    em.flush(customize=_spec_pool_indexer)
    return kp_topk, index_cols


def _emit_dsa_keypool_pack(
    em: MlaPassEmitter, *, kp_topk: TensorValue, tokens: int, index_cols: int, idx_spans: tuple[tuple[int, int], ...],
) -> TensorValue:
    """Emit pool index packing into dense token sparse index selection columns."""
    builder, cap_decl = em.builder, em.capture
    native_rows = tokens + 1
    pack_in_sh, pack_seq_sh, pack_out_sh = (native_rows, index_cols), (tokens,), (tokens, index_cols)
    pack_sem = VectorSemantics(
        inputs=((PortName("pool_indices"), _keypool_vec_port("pool_indices", DTypeCode.INT32, pack_in_sh)), (PortName("seq_lens"), _keypool_vec_port("seq_lens", DTypeCode.INT32, pack_seq_sh))),
        terms=(
            VectorTermBinding("gathered_slots", "indexed_move", "gather", ("pool_indices", "seq_lens"), pack_out_sh, DTypeCode.INT32),
            VectorTermBinding("seq_lens_view", "broadcast", "expand", ("seq_lens",), pack_out_sh, DTypeCode.INT32),
            VectorTermBinding("token_indices", "binary", "min", ("gathered_slots", "seq_lens_view"), pack_out_sh, DTypeCode.INT32),
        ),
        outputs=((PortName("token_indices"), _keypool_vec_port("token_indices", DTypeCode.INT32, pack_out_sh)),),
        independent_rows=0,
    )
    pack_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("token_indices"), Slot.of(DTypeCode.INT32), Slot.of(pack_out_sh)),), native_kinds=("_pack_indices_kernel",))
    kp_packed = builder.native_vector(
        ((PortName("pool_indices"), kp_topk),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(DTypeCode.INT32), native_call=Slot.of(pack_call),
        name="index_topk", capture=cap_decl,
    )[0]
    pack_sym = SymbolName("cann_keypool_pack")

    def _spec_kp_pack(node: SsaOpSpec) -> SsaOpSpec:
        idx_dep = node.data_deps[0] if node.data_deps else ""
        pack_in = (
            TensorGeometry(PortName("pool_indices"), Slot.of(DTypeCode.INT32), Slot.of(pack_in_sh), producer=Slot.of(NodeId(idx_dep)) if idx_dep else EMPTY_SLOT),
            TensorGeometry(PortName("seq_lens"), Slot.of(DTypeCode.INT32), Slot.of(pack_seq_sh)),
        )
        pack_out = (TensorGeometry(PortName("token_indices"), Slot.of(DTypeCode.INT32), Slot.of(pack_out_sh)),)
        pack_nc = NativeCallDeclaration(abi_id=Slot.of("_pack_indices_kernel"), caller=Slot.of("_pack_indices_kernel"), inputs=pack_in, outputs=pack_out, native_kinds=("_pack_indices_kernel",))
        kdecl = replace(node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(), native_requests=Slot.of(len(idx_spans) + 1), active_sequences=Slot.of(len(idx_spans)))
        return replace(
            node, semantics=Slot.of(pack_sem), logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pack_sym)),
            ports=replace(node.ports, tensor_inputs=pack_in, tensor_outputs=pack_out),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, native_kind=Slot.of(pack_sym), kernel=Slot.of(pack_sym), native_call=Slot.of(pack_nc), native_implementation=EMPTY_SLOT),
                kernels=Slot.of(kdecl),
                operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(index_cols))),
            ),
        )

    em.flush(customize=_spec_kp_pack)
    return kp_packed


def _update_keypool(
    em: MlaPassEmitter, normed: TensorValue, *, eff_idx_dt: DTypeCode, index_dim: int, index_pool_blocks: int,
    kernel_block: int, version: int,
) -> tuple[TensorValue, BufferName]:
    ctx = em.ctx
    rctx, pool = ctx.replica_ctx, ctx.plan.index_kpool
    tokens, hidden = normed.layout.shape
    batch = len(rctx.views)
    cap_rows = max(1, min(tokens, tokens // pool + batch))
    # The stable owner is the MTP module. Invocation prefixes identify calls, not pools.
    owner = f"draft.s{ctx.stage}.l{ctx.layer_idx}" if rctx.role == ExecutionRole.DRAFT.value else ctx.prefix
    kp_out = _emit_dsa_keypool_extract(
        em, normed=normed, tokens=tokens, hidden=hidden, pool=pool, batch=batch, cap_rows=cap_rows,
        index_dim=index_dim, state_prefix=owner, version=version,
    )
    return _emit_keypool_cache_write(
        em, kp_out=kp_out, eff_idx_dt=eff_idx_dt, pool=pool, cap_rows=cap_rows, index_dim=index_dim,
        index_pool_blocks=index_pool_blocks, kernel_block=kernel_block, state_prefix=owner, version=version,
    )


def emit_mtp_keypool(
    ctx: LayerBuildContext, normed: TensorValue, q_normed: TensorValue, *, version: int,
    previous: Slot[TensorValue], capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue, NodeId]:
    """Refresh K on each proposal, project Q and score only when the module has no reusable top-k."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    builder = LogicalGraphBuilder(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, stage=ctx.stage, role=rctx.role,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )
    em = MlaPassEmitter(builder, ctx, capture)
    blocks = rctx.kv_pool_num_blocks * max(1, rctx.block_size // rctx.kernel_block_size)
    idx_dt = resolve_effective_index_dtype(rctx)
    if previous.present:
        cached, _ = _update_keypool(
            em, normed, eff_idx_dt=idx_dt, index_dim=plan.index_dim, index_pool_blocks=blocks,
            kernel_block=rctx.kernel_block_size, version=version,
        )
        indices = previous.value
        rows, cols = indices.layout.shape
        if rows < rctx.active_tokens or cols != plan.index_topk + plan.index_kpool - 1:
            raise ModelingError(f"mtp_keypool_selection_shape_mismatch:{indices.layout.shape}:{rctx.active_tokens}")
        if rows != rctx.active_tokens:
            # Accepted rows vary by request. Narrowing a contiguous prefix would select
            # several tokens of the first request instead of one from each request.
            slots = _keypool_view(em, "slot_ids", (rctx.active_tokens,), DTypeCode.INT32)
            indices = builder.vector_ssa(
                (VectorTermBinding("selected", "indexed_move", "gather", ("indices", "slot_ids"),
                                   (rctx.active_tokens, cols), DTypeCode.INT32),),
                ((PortName("indices"), indices), (PortName("slot_ids"), slots)),
                family=OpFamilyId("tensor_select"), name="compact_topk_indices", capture=capture,
            )
            em.flush()
        return em.nodes, indices, NodeId(cached.producer)
    q = _emit_dsa_index_q_matmul(
        em, q_normed, index_heads=plan.index_heads, index_dim=plan.index_dim, idx_q_width=plan.q_lora_rank,
        act_dtype=rctx.act_dtype, qprof=resolve_mla_quant_profile(rctx, plan), stream="",
    )
    selected = _emit_dsa_keypool_branch(
        em, normed=normed, idx_q=q, eff_idx_dt=idx_dt, index_heads=plan.index_heads, index_dim=plan.index_dim,
        index_topk=plan.index_topk, index_pool_blocks=blocks, allocator_block=rctx.block_size,
        kernel_block=rctx.kernel_block_size, scan_lens=rctx.seq_lens, idx_spans=tuple(zip(rctx.q_lens, rctx.seq_lens, strict=True)),
        effective_kv_lens=rctx.seq_lens, explain=explain, weight_stream="", version=version,
    ).topk_indices
    if selected is None:
        raise ModelingError("mtp_keypool_selection_missing")
    return em.nodes, selected, NodeId(selected.producer)


def _emit_dsa_keypool_branch(
    em: MlaPassEmitter, *, normed: TensorValue, idx_q: TensorValue, eff_idx_dt: DTypeCode,
    index_heads: int, index_dim: int, index_topk: int, index_pool_blocks: int, allocator_block: int,
    kernel_block: int, scan_lens: tuple[int, ...], idx_spans: tuple[tuple[int, int], ...],
    effective_kv_lens: tuple[int, ...], explain: ExplainAccumulator, weight_stream: str, version: int = 0,
) -> IndexerBuildResult:
    ctx = em.ctx
    rctx, plan = ctx.replica_ctx, ctx.plan
    tokens, pool, batch = rctx.active_tokens, plan.index_kpool, len(rctx.views)
    idx_weights = _emit_keypool_head_weights(
        em, normed, eff_idx_dt=eff_idx_dt, index_heads=index_heads, weight_stream=weight_stream,
    )
    kp_cached, idx_pool_id = _update_keypool(
        em, normed, eff_idx_dt=eff_idx_dt, index_dim=index_dim, index_pool_blocks=index_pool_blocks,
        kernel_block=kernel_block, version=version,
    )
    dsa_weight_tail_id = f"{ctx.prefix}.index_weights_scale" if weight_stream else None
    kp_topk, index_cols = _emit_dsa_keypool_topk(
        em, idx_q=idx_q, idx_weights=idx_weights, kp_cached=kp_cached, idx_pool_id=idx_pool_id,
        eff_idx_dt=eff_idx_dt, tokens=tokens, pool=pool, batch=batch, index_heads=index_heads,
        index_dim=index_dim, index_topk=index_topk, index_pool_blocks=index_pool_blocks,
        allocator_block=allocator_block, kernel_block=kernel_block, scan_lens=scan_lens, idx_spans=idx_spans,
    )
    kp_packed = _emit_dsa_keypool_pack(em, kp_topk=kp_topk, tokens=tokens, index_cols=index_cols, idx_spans=idx_spans)
    explain.add_node(
        f"op:{ctx.prefix}.cann_pool_key_indexer", "logical_op", f"L{ctx.layer_idx} DSA keypool indexer",
        (("index_topk", str(index_topk)), ("allocator_block_size", str(allocator_block)), ("kernel_block_size", str(kernel_block)), ("sfa_dcp_sharded", "False")),
    )
    explain.link("policy:block_geometry", f"op:{ctx.prefix}.cann_pool_key_indexer", "binds_indexer_block_geometry")
    return IndexerBuildResult(
        topk_indices=kp_packed, effective_kv_lens=effective_kv_lens, is_dcp_sharded=False,
        index_pool_blocks=index_pool_blocks, index_block_size=kernel_block,
        dsa_weight_tail_id=dsa_weight_tail_id,
    )


def _emit_sharded_sort_gather_stage(
    em: MlaPassEmitter, *, sort_in: TensorValue, gather_values: TensorValue,
    is_a5: bool, sort_name: str, cast_name: str, gather_name: str,
) -> tuple[TensorValue, TensorValue]:
    """Sort one candidate key and apply its permutation to the paired value."""
    tile_shape = Slot.of(sort_in.layout.shape)
    sorted_values, indices = _emit_sharded_vector(
        em, name=sort_name, family=OpFamilyId("topk"), kernel="Sort",
        inputs=((PortName("x"), sort_in),),
        primary=TensorGeometry(PortName("values"), Slot.of(sort_in.dtype), tile_shape),
        extra_outputs=(TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT64), tile_shape),),
    )
    if not is_a5:
        (indices,) = _emit_sharded_vector(
            em, name=cast_name, family=OpFamilyId("cast"), kernel="Cast",
            inputs=((PortName("x"), indices),),
            primary=TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), tile_shape),
        )
    (gathered,) = _emit_sharded_vector(
        em, name=gather_name, family=OpFamilyId("elementwise"),
        kernel="GatherElements" if is_a5 else "GatherElementsV2",
        inputs=((PortName("x"), gather_values), (PortName("index"), indices)),
        primary=TensorGeometry(PortName("output"), Slot.of(gather_values.dtype), tile_shape),
    )
    return sorted_values, gathered


def _emit_tiled_candidate_merge(
    em: MlaPassEmitter, *, name: str, gathered: TensorValue, params: CandidateMergeParams,
    previous: TensorValue | None, native_kinds: tuple[str, ...], fused_sort: bool,
) -> TensorValue:
    """Write one out[start:end] slice and publish the initialized prefix of the same allocation."""
    rows, width = em.ctx.replica_ctx.active_tokens, params.top_k
    start = previous.layout.shape[0] if previous is not None else 0
    version = previous.state_version.value + 1 if previous is not None else 1
    target = TensorLayout.contiguous((rows, 1, width)).narrow(0, start, params.tile_rows)
    # distributed_topk returns [rows, 1, K]. The SSA consumer uses the same squeezed
    # [rows, K] view as the one-tile path, with only initialized rows visible.
    prefix = TensorLayout.contiguous((rows, width)).narrow(0, 0, start + params.tile_rows)
    prefix_layout = TensorLayoutDeclaration(Slot.of(prefix.shape), prefix.strides, Slot.of(prefix.storage_shape))
    output = TensorGeometry(_DCP_INDICES, Slot.of(DTypeCode.INT32), Slot.of(prefix.shape), Slot.of(prefix_layout))
    signature = NativeCallDeclaration(outputs=(output,), native_kinds=(native_kinds[0],))
    (published,) = em.builder.native_vector(
        ((PortName("x"), gathered),), family=OpFamilyId("topk"), native_call=Slot.of(signature),
        accepts_strided=True, name=name, capture=em.capture,
    )
    pool = BufferName(previous.storage if previous is not None else f"{published.producer}.{published.output}")
    prior: tuple[TensorGeometry, ...] = ()
    if previous is not None:
        prior = (TensorGeometry(
            _DCP_INDICES, Slot.of(previous.dtype), Slot.of(previous.layout.shape),
            producer=Slot.of(NodeId(previous.producer)), producer_port=Slot.of(PortName(str(previous.output))),
            data_version=Slot.of(previous.state_version.value),
        ),)
        em.builder.add_control_dep(published, previous)
    target_layout = TensorLayoutDeclaration(
        Slot.of(target.shape), target.strides, Slot.of(target.storage_shape), offset=target.offset,
    )
    write = TensorGeometry(
        _DCP_INDICES, Slot.of(DTypeCode.INT32), Slot.of(target.shape), Slot.of(target_layout),
        producer=Slot.of(NodeId(published.producer)), producer_port=Slot.of(_DCP_INDICES), data_version=Slot.of(version),
    )
    geometry = dense_four_layer_geometry(
        prefix.shape, DTypeCode.INT32, access_mode="write", abi_view_dims=Slot.of(target.shape),
        pool_dims=Slot.of(target.storage_shape), pool_id=Slot.of(pool),
    )
    geometry = replace(
        geometry,
        abi_physical_view=replace(geometry.abi_physical_view, strides=target.strides, element_offset=target.offset),
        step_access_footprint=replace(geometry.step_access_footprint, accessed_dims=target.shape, active_tokens=params.tile_rows),
    )

    def _finish(node: SsaOpSpec) -> SsaOpSpec:
        (result,) = node.ports.tensor_outputs
        # OpPortContract.alias_of denotes a zero-kernel view. This kernel writes
        # a slice of the backing allocation named by the versioned output.
        ports = replace(
            node.ports, primary_output=Slot.of(_DCP_INDICES), output_count=Slot.of(1),
            materialized=Slot.of(True),
            tensor_outputs=(replace(result, data_version=Slot.of(version)),),
            input_port_versions=prior, output_port_aliases=(write,), target_layout=write.layout,
        )
        lowering = replace(
            node.execution.lowering, kernel=Slot.of(SymbolName(native_kinds[0])),
            native_kinds=tuple(SymbolName(k) for k in native_kinds),
            native_implementation=Slot.of(replace(signature, outputs=(write,))),
        )
        execution = replace(
            node.execution, lowering=lowering,
            attention=replace(node.execution.attention, sharded_fused_sort=Slot.of(fused_sort)),
            kernels=Slot.of(KernelExecutionDeclarations(candidate_merge=Slot.of(params))),
        )
        return replace(node, ports=ports, execution=execution, port_geometries=(PortFourLayerGeometry(_DCP_INDICES, "output", geometry),))

    em.flush(customize=_finish)
    return replace(published, storage=pool.value, state_version=Slot.of(version))


def _index_plane_scatter(node: SsaOpSpec, *, valid_rows: Slot[int] = EMPTY_SLOT) -> SsaOpSpec:
    """Arch22 addresses each payload or scale by its page and offset."""
    (source,) = node.ports.tensor_inputs
    shape = source.shape.value
    target = TensorGeometry(PortName("cache"), source.dtype, source.shape)
    slots = TensorGeometry(PortName("slot_mapping"), Slot.of(DTypeCode.INT32), Slot.of((shape[0], 2)))
    symbol = SymbolName("ScatterNdUpdateSk")
    call = NativeCallDeclaration(
        abi_id=Slot.of("_C_ascend.npu_scatter_nd_update_sk"), native_kinds=(symbol.value,),
        inputs=(target, slots, replace(source, port=PortName("updates"))), outputs=(target,),
    )
    execution = node.execution
    if valid_rows.present and not 0 <= valid_rows.value <= shape[0]:
        raise ModelingError(f"index_scatter_slots_invalid:{valid_rows.value}:{shape[0]}")
    abi = replace(node.logical_attrs.abi.value_or(LogicalAbiDeclaration()), valid_store_rows=valid_rows)
    return replace(
        node, semantic_kind="indexer_quant_cache", logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(symbol), abi=Slot.of(abi)),
        quant=replace(node.quant, slot_dtype=Slot.of(DTypeCode.INT32), payload_dtype=source.dtype),
        ports=replace(node.ports, tensor_inputs=call.inputs),
        execution=replace(
            execution, attention=replace(execution.attention, cache_visible=Slot.of(True), valid_store_rows=valid_rows),
            lowering=replace(execution.lowering, native_kind=Slot.of(symbol), kernel=Slot.of(symbol),
                             native_implementation=Slot.of(call)),
        ),
    )


def _index_carry(node: SsaOpSpec) -> SsaOpSpec:
    """Keep the previous page version visible to QLI without launching an epilogue."""
    zero = Slot.of(0)
    return replace(
        node, semantic_kind="view",
        logical_attrs=replace(node.logical_attrs, cache_store_kind=Slot.of(DSA_INDEX_CARRY),
                              abi=Slot.of(LogicalAbiDeclaration(valid_store_rows=zero))),
        execution=replace(
            node.execution, attention=replace(node.execution.attention, valid_store_rows=zero),
            lowering=replace(node.execution.lowering, launch_count=zero),
        ),
    )


def _weighted_pool_reduction(spec: SparseIndexerKernelSpec) -> QuantIndexerV2Reduction:
    """Arch22 reduces a head vector with a 16-lane FP16 cube tile."""
    active, sentinels = 0, 0
    for queries, total in spec.request_spans:
        rows = min(spec.scanned_rows, total // spec.compress_ratio)
        # One non-sentinel slot means this query executes the reduction.
        active += visible_index_pairs(queries, total, spec.compress_ratio, min(rows, 1), causal=spec.causal)
        kept = visible_index_pairs(
            queries, total, spec.compress_ratio, min(rows, spec.topk_items), causal=spec.causal,
        )
        sentinels += queries * spec.topk_items - kept
    pairs = spec.visible_pairs()
    comparisons = pairs * log2(spec.topk_items) if spec.topk_items > 1 else float(pairs - active)
    return QuantIndexerV2Reduction(
        head_reduction_tile=CUBE_TILE_ALIGN, active_query_rows=active,
        weight_ops_per_head=1 + CUBE_TILE_ALIGN, topk_comparisons=comparisons, sentinel_fills=sentinels,
    )


def _emit_weighted_pool_indexer(
    em: MlaPassEmitter, spec: SparseIndexerKernelSpec, read: FourLayerTensorGeometry,
    query: TensorValue, key: TensorValue, weights: TensorValue,
    q_scale: TensorValue, k_scale: TensorValue | None, tails: tuple[str, ...],
) -> TensorValue:
    """Bind the five QLI V2 operands, preserving one descale per head or stored key."""
    b = em.builder
    tokens, heads, width = spec.query_tokens, spec.index_heads, spec.index_dim
    rows = sum(total // spec.compress_ratio for _, total in spec.request_spans)
    q = b.reshape(query, (tokens, heads, width))
    qs = b.reshape(q_scale, (tokens, heads))
    inputs: tuple[tuple[PortName, TensorValue, tuple[int, ...]], ...]
    if spec.quant_v2_vector_reduction:
        # The A5 ABI projector unpacks FP32 row scales from the key page
        # and restores the per-head scale of the flattened dynamic query.
        inputs = (
            (PortName("q"), query, (tokens * heads, width)),
            (PortName("w"), weights, (tokens, heads)),
            (PortName("k"), key, (rows, width + 4)),
        )
    else:
        if k_scale is None:
            raise ModelingError("weighted_indexer_requires_separate_key_scale")
        inputs = (
            (PortName("q"), q, q.layout.shape), (PortName("k"), key, (rows, width)),
            (PortName("w"), weights, (tokens, heads)), (PortName("q_descale"), qs, qs.layout.shape),
            (PortName("k_descale"), k_scale, (rows,)),
        )
    geometries = tuple(
        TensorGeometry(port, Slot.of(val.dtype), Slot.of(shape), producer=Slot.of(NodeId(val.producer)),
                       producer_port=Slot.of(PortName(str(val.output))))
        for port, val, shape in inputs
    )
    if spec.quant_v2_vector_reduction and not key.layout.shape[0]:
        # A carry reads the persistent page, not the BF16 projection.
        geometries = (*geometries[:2], TensorGeometry(
            PortName("key_cache"), Slot.of(spec.cache_dtype), Slot.of((rows, width + 4)),
        ))
    output_shape = (tokens, 1, spec.topk_items)
    physical_views: tuple[TensorGeometry, ...] = ()
    if spec.quant_v2_vector_reduction:
        physical_views = (
            replace(geometries[0], shape=Slot.of(q.layout.shape)),
            TensorGeometry(PortName("k"), Slot.of(key.dtype), Slot.of((rows, width))),
            geometries[1],
            TensorGeometry(PortName("q_descale"), Slot.of(qs.dtype), Slot.of(qs.layout.shape),
                           producer=Slot.of(NodeId(qs.producer)), producer_port=Slot.of(PortName(str(qs.output)))),
            TensorGeometry(PortName("k_descale"), Slot.of(DTypeCode.FP32), Slot.of((rows,))),
        )
    indices, scores = PortName("sparse_indices"), PortName("sparse_values")
    score_type = DTypeCode.BF16 if spec.quant_v2_vector_reduction else DTypeCode.FP32
    symbol = cann_symbols.QuantLightningIndexerV2 if spec.quant_v2_vector_reduction else "VllmAscendQuantLightningIndexerV2"
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol), native_kinds=(symbol,), inputs=geometries,
        outputs=(TensorGeometry(indices, Slot.of(DTypeCode.INT32), Slot.of(output_shape)),
                 TensorGeometry(scores, Slot.of(score_type), Slot.of(output_shape))),
    )
    extra = (
        ((PortName("w"), weights), (PortName("q_descale"), qs)) if spec.quant_v2_vector_reduction
        else tuple((port, val) for port, val, _ in islice(inputs, 2, None))
    )
    topk, _ = b.sparse_indexer(
        q, key, spec=spec, return_values=True, values_dtype=score_type, output_ports=Slot.of((indices, scores)),
        extra_inputs=extra, native_call=Slot.of(call),
        name="indexer", accepts_strided=True, capture=em.capture,
    )
    pairs = spec.visible_pairs()
    flops: tuple[tuple[ComputePrecision, float], ...] = (
        (_INDEXER_AIC_PRECISION_MAP[spec.query_dtype], float(2 * pairs * heads * width)),
    )
    if spec.quant_v2_reduction.present:
        # Arch22 reduces the head weights in a second Cube pass.
        cube, vector = spec.quant_v2_reduction.value.arithmetic(pairs, heads)
        flops += ((_INDEXER_AIC_PRECISION_MAP[spec.head_weight_dtype], float(cube)),)
    else:
        vector = float(4 * pairs * heads + tokens * spec.topk_items)
    work = ResourceWorkTerms(aic_flops=flops, aiv_ops=vector)

    def finalize(node: SsaOpSpec) -> SsaOpSpec:
        sym = Slot.of(SymbolName(symbol))
        low = replace(node.execution.lowering, native_kind=sym, native_implementation=Slot.of(call), resource_work=Slot.of(work))
        updated = replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=sym, source_views=physical_views),
            ports=replace(node.ports, source_views=physical_views),
            quant=replace(node.quant, input_dtype=Slot.of(spec.query_dtype), weight_dtype=Slot.of(spec.head_weight_dtype)),
            execution=replace(node.execution, lowering=low),
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", read),),
        )
        return attach_control_edges(updated, tails) if tails else updated

    em.flush(customize=finalize)
    return topk


def _mx_index_quant(node: SsaOpSpec) -> OpQuantContract:
    """E8M0 exponents travel as four bytes, including the paired int32 query view."""
    return replace(
        node.quant, input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.MXFP4),
        # The payload excludes its explicitly bound scale plane.
        payload_dtype=Slot.of(DTypeCode.FP4_E2M1), scale_dtype=Slot.of(DTypeCode.UINT8),
        scale_format=Slot.of(DTypeCode.FP8_E8M0), scale_count=Slot.of(MX_INDEX_SCALES),
        group_size=Slot.of(MX_INDEX_GROUP), packed_elements=Slot.of(2),
    )


def _mx_index_query(
    em: MlaPassEmitter, query: TensorValue, weights: TensorValue, stream: str,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Quantize each query head and apply the caller's 1/sqrt(D*H) in FP32."""
    b = em.builder
    tokens, heads, width = query.layout.shape
    if width != MX_INDEX_DIM or query.dtype != DTypeCode.BF16:
        raise ModelingError(f"mx_index_query_geometry:{width}:{query.dtype}")
    weight_shape = (tokens, heads)
    for name, family, kind in (
        ("index_weights_fp32", "cast", cann_symbols.Cast),
        ("index_weights_scale", "elementwise", "Mul"),
    ):
        call = NativeCallDeclaration(
            outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP32), Slot.of(weight_shape)),),
            native_kinds=(kind,),
        )
        weights, = b.native_vector(
            ((PortName("x"), weights),), family=OpFamilyId(family), native_call=Slot.of(call),
            name=name, stream=stream, capture=em.capture,
        )
        if family == OpKind.ELEMENTWISE.value:
            em.flush(customize=lambda node: replace(
                node, execution=replace(
                    node.execution, attention=replace(node.execution.attention, softmax_scale=Slot.of(1.0 / sqrt(width * heads))),
                ),
            ))
        else:
            em.flush()
    rows = tokens * heads
    flat = b.reshape(query, (rows, width))
    symbol = "_quantize_mxfp4_indexer_kernel"
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol), native_kinds=(symbol,),
        outputs=(
            TensorGeometry(PortName("payload"), Slot.of(DTypeCode.FP4_E2M1), Slot.of((rows, width))),
            TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP8_E8M0), Slot.of((rows, MX_INDEX_SCALES))),
        ),
    )
    payload, scales = b.native_vector(
        ((PortName("x"), flat),), family=OpFamilyId("quantize"), native_call=Slot.of(call),
        name="index_query_quantize", capture=em.capture,
    )
    # Let the hub derive the query ABI from the quant contract. A partial
    # indexer ABI would suppress hydration of the per-row scale count.
    em.flush(customize=lambda node: replace(
        node, quant=_mx_index_quant(node),
        execution=replace(
            node.execution, attention=replace(node.execution.attention, cache_representation=Slot.of(MX_INDEX_CACHE)),
            token_work=replace(node.execution.token_work, expected_rows=Slot.of(float(rows))),
        ),
    ))
    return payload, scales, weights


def _mx_index_write(
    em: MlaPassEmitter, key: TensorValue, pool: BufferName, blocks: int, block_size: int,
    write_lens: tuple[int, ...],
) -> None:
    """Read T keys and T (page, slot) pairs. Both stores apply the same validity mask."""
    b, ctx = em.builder, em.ctx
    tokens, width = key.layout.shape
    rows = sum(write_lens)
    if width != MX_INDEX_DIM or key.dtype != DTypeCode.BF16 or not 0 <= rows <= tokens:
        raise ModelingError(f"mx_index_cache_geometry:{width}:{key.dtype}:{rows}:{tokens}")
    state = StateHandleId(f"{ctx.prefix}.dsa_index")
    b.declare_state(state, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    alias = b.advance_state_alias(state, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(pool))
    geom = make_paged_kv_geom(
        seq_lens=write_lens, num_blocks=blocks, block_size=block_size, head_dim=MX_INDEX_ROW_BYTES,
        dtype=DTypeCode.UINT8, pool_id=pool, access_mode="write",
    )
    b.cache_store_multi(
        key, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1),
        kv_layout="PA_BBND", cache_format=Slot.of(MX_INDEX_CACHE),
        compressed_planes=(CompressedCachePlaneSpec(
            PortName("key_cache"), DTypeCode.FP4_E2M1, (width,), scale_port=Slot.of(PortName("index_scales")),
            scale_dtype=Slot.of(DTypeCode.FP8_E8M0), scale_group_size=MX_INDEX_GROUP,
        ),),
        port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", geom),),
        state_aliases=(alias,), name="index_cache_store",
    )

    def masked_store(node: SsaOpSpec) -> SsaOpSpec:
        outputs = tuple(
            TensorSpec(out.name, (rows, out.shape[1]), out.dtype, tensor_bytes((rows, out.shape[1]), out.dtype))
            for out in node.logical_outputs
        )
        ports = tuple(
            TensorGeometry(PortName(out.name), Slot.of(out.dtype), Slot.of(out.shape), storage_bytes=Slot.of(out.logical_bytes))
            for out in outputs
        )
        kind = Slot.of(SymbolName("quantize_mxfp4_indexer"))
        # An in-place partial rotary publishes its input view. The store
        # consumes the sole result regardless of that ABI's output label.
        source, = node.ports.tensor_inputs
        call = NativeCallDeclaration(
            abi_id=Slot.of("_write_mxfp4_indexer_cache_kernel"), native_kinds=(kind.value.value,),
            inputs=(replace(source, producer_port=EMPTY_SLOT),), outputs=ports,
        )
        return replace(
            node, semantic_kind="indexer_quant_cache", logical_outputs=outputs, capture=em.capture,
            ports=replace(node.ports, tensor_outputs=ports, primary_output=Slot.of(PortName("key_cache"))),
            logical_attrs=replace(node.logical_attrs, native_kind=kind),
            quant=replace(_mx_index_quant(node), slot_dtype=Slot.of(DTypeCode.INT32)),
            execution=replace(
                node.execution, lowering=replace(node.execution.lowering, native_kind=kind, native_implementation=Slot.of(call)),
                token_work=replace(node.execution.token_work, token_aligned_rows=Slot.of(tokens)),
                attention=replace(node.execution.attention, valid_store_rows=Slot.of(rows),
                                  cache_representation=Slot.of(MX_INDEX_CACHE), kv_plane_count=Slot.of(1)),
            ),
        )

    em.flush(customize=masked_store)


def _candidate_inputs(em: MlaPassEmitter, tokens: int) -> tuple[tuple[PortName, TensorValue], ...]:
    """Bind both optional inputs to their local source or the last PP hop."""
    ctx = em.ctx
    rctx, plan = ctx.replica_ctx, ctx.plan
    owner = plan.candidate_source_layer_id
    if not 0 <= owner < plan.index or not rctx.model.layer_plans[owner].owns_candidate_blocks:
        raise ModelingError(f"indexer_candidate_owner_invalid:{plan.index}:{owner}")
    stage = owner_stage_for_layer(rctx, ctx.stage, owner)
    start = sum(rctx.scenario.parallel.pp_layer_partition[:ctx.stage])
    result: list[tuple[PortName, TensorValue]] = []
    for name, shape, imported in (
        ("candidate_block_indices", (tokens, 1, plan.candidate_topk_blocks), "candidates_import"),
        ("candidate_block_length", (tokens, 1), "candidate_lengths_import"),
    ):
        source = f"s{stage}.l{owner}.indexer" if stage == ctx.stage else f"s{ctx.stage}.l{start}.{imported}"
        port = PortName(name if stage == ctx.stage else "output")
        result.append((PortName(name), em.builder.input(name, shape, DTypeCode.INT32, producer=NodeId(source), port=port)))
    return tuple(result)


def _publish_candidates(node: SsaOpSpec, tokens: int, blocks: int) -> SsaOpSpec:
    """Only a candidate source allocates the two nonempty block selection outputs."""
    outputs, ports = node.logical_outputs, node.ports.tensor_outputs
    for name, shape in (("candidate_block_indices", (tokens, 1, blocks)), ("candidate_block_length", (tokens, 1))):
        outputs += (TensorSpec(name, shape, DTypeCode.INT32, tensor_bytes(shape, DTypeCode.INT32)),)
        ports += (TensorGeometry(PortName(name), Slot.of(DTypeCode.INT32), Slot.of(shape)),)
    return replace(node, logical_outputs=outputs, ports=replace(node.ports, tensor_outputs=ports, output_count=Slot.of(len(ports))))


def _candidate_page_indexer(
    em: MlaPassEmitter, spec: SparseIndexerKernelSpec, read: FourLayerTensorGeometry,
    query: TensorValue, key: TensorValue, weights: TensorValue,
    q_scale: TensorValue, k_scale: TensorValue, tails: tuple[str, ...],
) -> TensorValue:
    """Bind the INT8 QLI caller with independent FP16 descales and optional candidate pages.

    The candidate adaptor dispatches the same five-operand QLI V2 core.
    With return_value=0 the score buffer has no elements. Mode 1 produces
    two extra arrays, and mode 2 reads them from the candidate owner.
    """
    b, plan = em.builder, em.ctx.plan
    tokens, heads, width = spec.query_tokens, spec.index_heads, spec.index_dim
    rows = sum(total // spec.compress_ratio for _, total in spec.request_spans)
    candidates = _candidate_inputs(em, tokens) if plan.candidate_filter else ()
    args = (
        (PortName("q"), b.reshape(query, (tokens, heads, width)), (tokens, heads, width)),
        (PortName("k"), key, (rows, width)), (PortName("w"), weights, (tokens, heads)),
        (PortName("q_descale"), b.reshape(q_scale, (tokens, heads)), (tokens, heads)),
        (PortName("k_descale"), k_scale, (rows,)),
    )
    operands = tuple(
        TensorGeometry(port, Slot.of(value.dtype), Slot.of(shape),
                       producer=Slot.of(NodeId(value.producer)), producer_port=Slot.of(PortName(str(value.output))))
        for port, value, shape in args
    )
    optional = tuple(
        TensorGeometry(port, Slot.of(value.dtype), Slot.of(value.layout.shape),
                       producer=Slot.of(NodeId(value.producer)), producer_port=Slot.of(PortName(str(value.output))))
        for port, value in candidates
    )
    symbol = cann_symbols.QuantLightningIndexerV2
    # Present each payload next to its scale to the INT8 ABI projector.
    q, k, w, qs, ks = operands
    ctx = em.ctx
    source = Slot.of(ctx.replica_ctx.scenario.stack_profile.candidate_indexer_source)
    if owner_stage_for_layer(ctx.replica_ctx, ctx.stage, plan.index_k_owner_layer_id) != ctx.stage:
        k = replace(k, producer_port=Slot.of(PortName("var")))
        ks = replace(ks, producer_port=Slot.of(PortName("var")))
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol), native_kinds=(symbol,), inputs=(q, qs, w, k, ks), source=source,
        outputs=(TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((tokens, 1, spec.topk_items))),),
    )
    result = b.sparse_indexer(
        args[0][1], key, spec=spec, native_call=Slot.of(call),
        extra_inputs=(*tuple((port, val) for port, val, _ in islice(args, 2, None)), *candidates),
        name="indexer", accepts_strided=True, capture=em.capture,
    )

    def finalize(node: SsaOpSpec) -> SsaOpSpec:
        if plan.owns_candidate_blocks:
            node = _publish_candidates(node, tokens, plan.candidate_topk_blocks)
        sym = Slot.of(SymbolName(symbol))
        views = (*operands, *optional)
        low = replace(node.execution.lowering, native_kind=sym, native_implementation=Slot.of(call))
        updated = replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=sym, source_views=views, source=source),
            ports=replace(node.ports, tensor_inputs=operands, source_views=views),
            execution=replace(
                node.execution, lowering=low,
                attention=replace(node.execution.attention, index_candidate_filter=Slot.of(plan.candidate_filter)),
            ),
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", read),),
        )
        return attach_control_edges(updated, tails)

    em.flush(customize=finalize)
    return result


def _mx_indexer(
    em: MlaPassEmitter, spec: SparseIndexerKernelSpec, blocks: int,
    query: TensorValue, key: TensorValue | None, weights: TensorValue, stream: str,
) -> TensorValue:
    """Bind query bytes, group exponents, weights and the owner's resident key planes."""
    ctx, b = em.ctx, em.builder
    plan, rctx = ctx.plan, ctx.replica_ctx
    tokens, heads, width = spec.query_tokens, spec.index_heads, spec.index_dim
    owner = plan.index_k_owner_layer_id
    stage = owner_stage_for_layer(rctx, ctx.stage, owner)
    prefix = f"s{ctx.stage}.l{owner}"
    pool = BufferName(f"{prefix}.dsa_index_pool")
    ratio = spec.compress_ratio
    read_lens = tuple(total // ratio for _, total in spec.request_spans)
    write_lens = tuple(total // ratio - (total - q) // ratio for q, total in spec.request_spans)
    candidate_source = plan.owns_candidate_blocks
    if key is not None:
        _mx_index_write(em, key, pool, blocks, spec.page_size, write_lens)
    if candidate_source:
        if key is None or ratio != 1:
            raise ModelingError("mx_candidate_source_requires_uncompressed_owned_key")
        fold_index_cache(em, sum(write_lens), spec.page_size, plan)
    q, qs, w = _mx_index_query(em, query, weights, stream)
    read = make_paged_kv_geom(
        seq_lens=read_lens, num_blocks=blocks, block_size=spec.page_size, head_dim=MX_INDEX_ROW_BYTES,
        dtype=DTypeCode.UINT8, pool_id=pool, access_mode="read",
    )
    rows = sum(read_lens)
    operands: list[tuple[PortName, TensorValue]] = [
        (PortName("q"), q), (PortName("index_scales"), qs), (PortName("w"), w),
    ]
    if plan.candidate_filter:
        if plan.candidate_source_layer_id != owner or plan.candidate_block_size != MX_FOLD_ROWS:
            raise ModelingError("mx_index_filter_candidate_owner_or_block_mismatch")
        if plan.candidate_topk_blocks <= 0:
            raise ModelingError("mx_index_filter_requires_candidate_blocks")
        # Runtime candidate lengths can be smaller than the declared capacity.
        # Bound the scan only. The folded cache still addresses the full history.
        spec = replace(spec, scanned_rows=candidate_valid_rows(
            spec.scanned_rows, blocks=plan.candidate_topk_blocks, block_size=plan.candidate_block_size,
        ))
        symbol = PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER
        native = cann_symbols.QuantSparseLightningIndexer
        start = owner if stage == ctx.stage else sum(rctx.scenario.parallel.pp_layer_partition[:ctx.stage])
        folded = b.input(
            "folded_cache", (ceil(rows / plan.candidate_block_size), 1, plan.candidate_block_size * MX_INDEX_ROW_BYTES),
            DTypeCode.UINT8, producer=NodeId(f"s{ctx.stage}.l{start}.index_cache_fold"), port=PortName("folded_cache"),
        )
        operands.append((PortName("folded_cache"), folded))
        operands.extend(_candidate_inputs(em, tokens))
    else:
        symbol = PACKAGED_QUANT_LIGHTNING_INDEXER
        native = cann_symbols.QuantLightningIndexerV2
        store = NodeId(f"{prefix}.index_cache_store")
        for name, size, dtype in (("key_cache", width, DTypeCode.FP4_E2M1), ("index_scales", MX_INDEX_SCALES, DTypeCode.FP8_E8M0)):
            val = b.input(name, (rows, size), dtype, producer=store, port=PortName(name))
            operands.append((PortName("k" if name == "key_cache" else "k_descale"), val))
    geoms = tuple(
        TensorGeometry(
            port, Slot.of(val.dtype), Slot.of(val.layout.shape),
            layout=Slot.of(TensorLayoutDeclaration(format="PA_BBND")) if port.value == "folded_cache" else EMPTY_SLOT,
            producer=Slot.of(NodeId(val.producer)), producer_port=Slot.of(PortName(str(val.output))),
        )
        for port, val in operands
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol), native_kinds=(native,), inputs=geoms,
        outputs=(TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((tokens, spec.topk_items))),),
    )
    sem = SparseIndexerSemantics(
        "quant_lightning_mxfp4", heads, width, spec.topk_items, spec.page_size, owner,
        ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, 2, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW),
    )
    out = b.sparse_indexer(
        q, spec=spec, extra_inputs=operands[1:], native_call=Slot.of(call), semantics=Slot.of(sem),
        accepts_strided=True, name="indexer", capture=em.capture,
    )
    pairs = spec.visible_pairs()
    # ReLU and a weighted product for every head, H-1 adds for the
    # reduction. The leaf accounts for the selected top-k algorithm.
    work = ResourceWorkTerms(
        aic_flops=(("mxfp4", float(2 * pairs * heads * width)),),
        aiv_ops=float(pairs * (3 * heads - 1)),
    )

    def finalize(node: SsaOpSpec) -> SsaOpSpec:
        if candidate_source:
            node = _publish_candidates(node, tokens, plan.candidate_topk_blocks)
        return replace(
            node, logical_attrs=replace(node.logical_attrs, abi=Slot.of(MX_INDEX_ABI)),
            quant=replace(node.quant, input_dtype=Slot.of(DTypeCode.MXFP4), weight_dtype=Slot.of(DTypeCode.FP32)),
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", read),),
            execution=replace(node.execution, lowering=replace(
                node.execution.lowering, native_kind=Slot.of(SymbolName(native)), native_implementation=Slot.of(call),
                resource_work=Slot.of(work),
            )),
        )

    em.flush(customize=finalize)
    return out


def _prepare_indexer_indices(
    em: MlaPassEmitter, selected: TensorValue, tokens: int, topk: int,
) -> tuple[TensorValue, TensorValue]:
    """Filter causal indices against positions and publish lengths alongside the ordered IDs."""
    shape = (tokens, topk)
    if em.ctx.plan.compress_ratio not in {1, 2} or selected.dtype != DTypeCode.INT32 or not 1 <= topk <= 2048:
        raise ModelingError(f"invalid_candidate_indices:{em.ctx.plan.compress_ratio}:{selected.dtype}:{topk}")
    symbol = "_prepare_indexer_indices_kernel"
    kind = Slot.of(SymbolName(symbol))
    outputs = (
        TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(shape)),
        TensorGeometry(PortName("candidate_lengths"), Slot.of(DTypeCode.INT32), Slot.of((tokens, 1))),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol), native_kinds=(symbol,),
        inputs=(
            TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(shape),
                           producer=Slot.of(NodeId(selected.producer)), producer_port=Slot.of(PortName(str(selected.output)))),
            TensorGeometry(PortName("positions"), Slot.of(DTypeCode.INT64), Slot.of((tokens,))),
        ),
        outputs=(outputs[0], replace(outputs[1], port=PortName("lengths"))),
    )
    indices, lengths = em.builder.native_vector(
        ((PortName("indices"), selected), (PortName("positions"), em.builder.input("positions", (tokens,), DTypeCode.INT64))),
        family=OpFamilyId("elementwise"), native_call=Slot.of(replace(call, outputs=outputs)),
        name="prepare_indexer_indices", capture=em.capture,
    )
    em.flush(customize=lambda node: replace(
        node, ports=replace(node.ports, tensor_outputs=outputs),
        execution=replace(
            node.execution, attention=replace(node.execution.attention, compress_ratio=Slot.of(em.ctx.plan.compress_ratio)),
            lowering=replace(node.execution.lowering, native_kind=kind, native_implementation=Slot.of(call)),
        ),
    ))
    return indices, lengths


@dataclass(frozen=True, slots=True)
class _IndexGeometry:
    """Local page geometry, request spans and sharing decisions for one indexer."""

    tokens: int
    heads: int
    width: int
    topk: int
    kernel_block: int
    allocator_block: int
    pool_blocks: int
    dtype: DTypeCode
    kv_lens: tuple[int, ...]
    scan_lens: tuple[int, ...]
    write_lens: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    owns_key: bool
    needs_query: bool
    shares_key: bool
    shares_topk: bool
    dcp_sharded: bool
    weighted_index: bool
    candidate_index: bool
    supports_fp8: bool

    @property
    def int8(self) -> bool:
        return self.dtype == DTypeCode.INT8

    @property
    def fp8(self) -> bool:
        return self.dtype == DTypeCode.FP8_E4M3

    @property
    def quantized(self) -> bool:
        return self.int8 or (self.fp8 and self.supports_fp8)


def _resolve_index_geometry(ctx: LayerBuildContext) -> _IndexGeometry | IndexerBuildResult:
    """Keep no-index layers out of the DCP and candidate-selection paths."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    owns_ik = bool(plan.owns_index_k)
    needs_q = bool(plan.indexer or plan.owns_topk or plan.index_query_per_layer)
    shares_ik = (not owns_ik) and 0 <= plan.index_k_owner_layer_id < plan.index
    shares_topk = (not needs_q) and 0 <= plan.topk_owner_layer_id < plan.index
    index_heads, index_dim, index_topk = plan.index_heads or 64, plan.index_dim or 128, plan.index_topk or 2048
    allocator_block, kernel_block = rctx.block_size, rctx.kernel_block_size
    index_pool_blocks = rctx.kv_pool_num_blocks * max(1, allocator_block // max(1, kernel_block))
    eff_idx_dt = resolve_effective_index_dtype(rctx)
    effective_kv_lens = resolve_effective_kv_lens(rctx, plan, has_indexer=(owns_ik or needs_q or shares_ik or shares_topk), index_topk=index_topk)
    if not owns_ik and not needs_q and not shares_ik and not shares_topk:
        return IndexerBuildResult(None, effective_kv_lens, False, index_pool_blocks, kernel_block)
    dcp = rctx.scenario.parallel.dcp
    eff_sharded_idx = (
        rctx.scenario.moe_comm.sfa_dcp_sharded_indexer
        if is_set(rctx.scenario.spec.opt.sfa_dcp_sharded_indexer)
        else dcp_indexer_sharded(rctx.model, Slot.of(rctx.runtime))
    )
    dcp_sharded = bool(eff_sharded_idx and dcp > 1 and owns_ik and needs_q)
    scan_lens = tuple(ceil(s / dcp) for s in rctx.seq_lens) if dcp_sharded else rctx.seq_lens
    # Preserve each request's causal range separately from the local scan.
    # DCP changes the shard read extent, never the original sequence.
    idx_spans = tuple(zip(rctx.q_lens, rctx.seq_lens, strict=True))
    is_int8_idx = eff_idx_dt == DTypeCode.INT8
    weighted_index = (
        is_mqsmla_plan(plan) and plan.compressor_kind == CompressorKind.WEIGHTED_POOL
        and plan.compress_ratio > 1 and plan.index_input == IndexInput.HIDDEN and not dcp_sharded
    )
    candidate_index = is_mqsmla_plan(plan) and plan.index_input == IndexInput.COMPRESSED and is_int8_idx and not dcp_sharded
    write_lens = rctx.q_lens
    if weighted_index or candidate_index:
        ratio = plan.compress_ratio
        write_lens = tuple(total // ratio - (total - q) // ratio for q, total in idx_spans)
    return _IndexGeometry(
        tokens=rctx.active_tokens, heads=index_heads, width=index_dim, topk=index_topk,
        kernel_block=kernel_block, allocator_block=allocator_block, pool_blocks=index_pool_blocks,
        dtype=eff_idx_dt, kv_lens=effective_kv_lens, scan_lens=scan_lens, write_lens=write_lens,
        spans=idx_spans, owns_key=owns_ik, needs_query=needs_q, shares_key=shares_ik,
        shares_topk=shares_topk, dcp_sharded=dcp_sharded, weighted_index=weighted_index,
        candidate_index=candidate_index, supports_fp8=rctx.scenario.stack_policy_bundle.quant_cache.supports_fp8_kv_and_compute,
    )


def _shared_index_results(
    em: MlaPassEmitter, geo: _IndexGeometry, normed: TensorValue,
) -> Slot[IndexerBuildResult]:
    """Consumers reuse either the owner's chosen rows or its resident key pages."""
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    if geo.shares_topk:
        topk_stage = owner_stage_for_layer(rctx, ctx.stage, plan.topk_owner_layer_id)
        if is_mqsmla_plan(plan) and plan.index_input == IndexInput.COMPRESSED:
            # Consumers reuse the selected IDs and lengths. They do not
            # rescan the producer's index-K cache.
            source = f"s{topk_stage}.l{plan.topk_owner_layer_id}.prepare_indexer_indices"
            length_source, length_port = source, "candidate_lengths"
            if topk_stage != ctx.stage:
                start = sum(rctx.scenario.parallel.pp_layer_partition[:ctx.stage])
                source = f"s{ctx.stage}.l{start}.topk_transfer"
                length_source, length_port = f"s{ctx.stage}.l{start}.topk_lengths_transfer", "output"
            ids = builder.input("topk_indices", (geo.tokens, geo.topk), DTypeCode.INT32,
                                producer=NodeId(source), port=PortName("output"))
            lengths = builder.input("topk_lengths", (geo.tokens, 1), DTypeCode.INT32,
                                    producer=NodeId(length_source), port=PortName(length_port))
            return Slot.of(IndexerBuildResult(
                ids, geo.kv_lens, False, geo.pool_blocks, geo.kernel_block,
                shared_topk_read_bytes=float(geo.tokens * geo.topk * 4), topk_lengths=Slot.of(lengths),
            ))
        owner_idx_id = NodeId(f"s{topk_stage}.l{plan.topk_owner_layer_id}.indexer")
        shared_topk = builder.input("sparse_indices", (geo.tokens, 1, geo.topk), DTypeCode.INT32, producer=owner_idx_id, port=PortName("sparse_indices"))
        ik_owner = plan.index_k_owner_layer_id if plan.index_k_owner_layer_id >= 0 else plan.topk_owner_layer_id
        ik_stage = owner_stage_for_layer(rctx, ctx.stage, ik_owner)
        owner_pool = BufferName(f"s{ik_stage}.l{ik_owner}.dsa_index_pool")
        idx_read = make_paged_kv_geom(seq_lens=geo.scan_lens, num_blocks=geo.pool_blocks, block_size=geo.kernel_block, head_dim=geo.width, dtype=geo.dtype, pool_id=owner_pool, access_mode="read")
        em.flush()
        return Slot.of(IndexerBuildResult(
            topk_indices=shared_topk, effective_kv_lens=geo.kv_lens, is_dcp_sharded=False,
            index_pool_blocks=geo.pool_blocks, index_block_size=geo.kernel_block,
            shared_read_geometries=(PortFourLayerGeometry(PortName("index_cache"), "input", idx_read),),
            shared_topk_read_bytes=float(max(1, geo.tokens * geo.topk * 4)),
        ))

    if geo.shares_key and not geo.needs_query:
        ik_stage = owner_stage_for_layer(rctx, ctx.stage, plan.index_k_owner_layer_id)
        owner_pool = BufferName(f"s{ik_stage}.l{plan.index_k_owner_layer_id}.dsa_index_pool")
        idx_read = make_paged_kv_geom(seq_lens=geo.scan_lens, num_blocks=geo.pool_blocks, block_size=geo.kernel_block, head_dim=geo.width, dtype=geo.dtype, pool_id=owner_pool, access_mode="read")
        sh_q_dt, sh_w_dt = (DTypeCode.INT8, DTypeCode.FP16) if geo.int8 else (rctx.act_dtype, rctx.act_dtype)
        sh_q = builder.input("query", (geo.tokens, geo.heads, geo.width), sh_q_dt)
        sh_k = builder.input("key", (geo.tokens, geo.width), geo.dtype)
        sh_w = builder.input("weights", (geo.tokens, geo.heads), sh_w_dt)
        sh_b, sh_c = (sh_w, (PortName("k"), sh_k)) if geo.int8 else (sh_k, (PortName("weights"), sh_w))
        shared_spec = SparseIndexerKernelSpec(
            variant="lightning_indexer_fused_topk", batch_size=len(geo.spans), query_tokens=geo.tokens, scanned_rows=max(geo.scan_lens, default=0),
            index_heads=geo.heads, index_dim=geo.width, page_size=geo.kernel_block, manager_block_size=geo.allocator_block, topk_items=geo.topk,
            fused_topk=True, causal=not plan.noncausal_attention, s2_splits=1, request_spans=geo.spans,
            query_dtype=sh_q_dt, cache_dtype=geo.dtype, head_weight_dtype=sh_w_dt, output_dtype=DTypeCode.INT32,
        )
        topk_out = builder.sparse_indexer(sh_q, sh_b, kind="indexer", spec=shared_spec, extra_inputs=(sh_c,), name="indexer", accepts_strided=True, capture=cap_decl)
        builder.add_control_dep(topk_out, normed)
        em.flush(customize=lambda node: _specialize_indexer_node(
            node, tokens=geo.tokens, index_heads=geo.heads, index_dim=geo.width, index_topk=geo.topk,
            is_quant_indexer=geo.int8, use_complete_qli_v2=False, is_dcp_sharded=False,
            idx_read_geom=idx_read,
        ) if node.op_id == f"{ctx.prefix}.indexer" else node)
        return Slot.of(IndexerBuildResult(
            topk_indices=topk_out, effective_kv_lens=geo.kv_lens, is_dcp_sharded=False,
            index_pool_blocks=geo.pool_blocks, index_block_size=geo.kernel_block,
        ))
    return EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _IndexProjection:
    """Unquantized index projections, before rotary and basis transforms."""

    query: TensorValue
    key: Slot[TensorValue]
    weights: TensorValue
    aux_stream: str
    weight_stream: str
    rotate_basis: bool


def _compress_index_keys(
    em: MlaPassEmitter, geo: _IndexGeometry, normed: TensorValue, *, has_conv_state: bool,
) -> TensorValue:
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    hidden = rctx.model.hidden_size
    idx_exp = max(1, plan.compressor_width)
    idx_comp_dim = geo.width * idx_exp
    is_gated_ring = plan.compressor_kind == CompressorKind.GATED_RING
    if is_gated_ring:
        idx_comp_in = builder.native_vector(((PortName("x"), normed),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP32), name="index_compress_input_cast", capture=cap_decl)[0]
        idx_cv = builder.matmul(idx_comp_in, weight_shape=(idx_comp_dim, hidden), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name="index_compress_values", capture=cap_decl)
        idx_cg = builder.matmul(idx_comp_in, weight_shape=(idx_comp_dim, hidden), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name="index_compress_gates", capture=cap_decl)
    else:
        idx_cv = builder.matmul(normed, weight_shape=(idx_comp_dim, hidden), transpose_b=True, name="index_compress_values", capture=cap_decl)
        idx_cg = builder.matmul(normed, weight_shape=(idx_comp_dim, hidden), transpose_b=True, name="index_compress_gates", capture=cap_decl)
    em.flush()
    idx_conv_alias: StateAliasSpec | None = None
    if not has_conv_state:
        cid = StateHandleId(f"{ctx.prefix}.conv")
        builder.declare_state(cid, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        idx_conv_alias = builder.advance_state_alias(cid, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.idx_compressor_ring_pool")))
    idx_pool_params = CompressionPoolParams(
        completed_rows=max(1, geo.tokens // max(1, plan.compress_ratio)),
        ratio=plan.compress_ratio, width=geo.width, expansion=idx_exp, valid_rows=geo.tokens, index_pool=True,
    )
    if is_gated_ring:
        idx_pool_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(rctx.act_dtype), Slot.of((geo.tokens, geo.width))),))
        idx_cp = builder.native_vector(((PortName("values"), idx_cv), (PortName("gates"), idx_cg)), family=OpFamilyId("elementwise"), output_dtype=Slot.of(rctx.act_dtype), native_call=Slot.of(idx_pool_call), name="index_compress_pool", capture=cap_decl)[0]
        em.flush(customize=lambda node: specialize_compressor_pool_node(
            node, is_gated_ring=True, conv_alias=idx_conv_alias, pool_params=idx_pool_params, compress_ratio=plan.compress_ratio, tokens=geo.tokens, act_dtype=rctx.act_dtype,
        ))
        idx_ring_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((max(1, geo.tokens), 2 * idx_comp_dim))),))
        builder.native_vector(((PortName("values"), idx_cv), (PortName("gates"), idx_cg), (PortName("pooled"), idx_cp)), family=OpFamilyId("cache_store"), output_dtype=Slot.of(DTypeCode.FP32), native_call=Slot.of(idx_ring_call), name="index_compress_ring_cache_update", capture=cap_decl)
        em.flush(customize=lambda node: specialize_compressor_ring_node(node, idx_conv_alias))
    else:
        idx_comp_call = NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.Compressor),
            inputs=(TensorGeometry(PortName("kv"), Slot.of(rctx.act_dtype), Slot.of((geo.tokens, idx_comp_dim)), producer=Slot.of(NodeId(idx_cv.producer))), TensorGeometry(PortName("score"), Slot.of(rctx.act_dtype), Slot.of((geo.tokens, idx_comp_dim)), producer=Slot.of(NodeId(idx_cg.producer)))),
            outputs=(TensorGeometry(PortName("out"), Slot.of(rctx.act_dtype), Slot.of((geo.tokens, geo.width))),),
            native_kinds=(cann_symbols.Compressor,),
        )
        idx_weight = compressor_norm_weight(em, "index_compress_norm", geo.width)
        idx_cp = builder.native_vector(
            ((PortName("kv"), idx_cv), (PortName("score"), idx_cg), (PortName("norm_weight"), idx_weight)),
            family=OpFamilyId("elementwise"), output_dtype=Slot.of(rctx.act_dtype),
            native_call=Slot.of(idx_comp_call), name="index_compress_pool", capture=cap_decl,
        )[0]
        em.flush(customize=lambda node: specialize_compressor_pool_node(
            node, is_gated_ring=False, conv_alias=idx_conv_alias, pool_params=idx_pool_params, compress_ratio=plan.compress_ratio, tokens=geo.tokens, act_dtype=rctx.act_dtype,
        ))
    idx_k_normed = (
        builder.norm(idx_cp, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="index_compress_norm").normed
        if is_gated_ring else idx_cp
    )
    return idx_k_normed


def _project_index_inputs(
    em: MlaPassEmitter, geo: _IndexGeometry, normed: TensorValue, q_normed: TensorValue | None,
    qprof: MlaQuantProfile, comp_normed: TensorValue | None, has_conv_state: bool,
    weight_stream: str, explain: ExplainAccumulator,
) -> _IndexProjection | IndexerBuildResult:
    """Emit projections in launch order. The pooled branch owns its entire selection."""
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    dcp, hidden, q_lora = rctx.scenario.parallel.dcp, rctx.model.hidden_size, plan.q_lora_rank
    use_aux_stream = (
        plan.mla_variant == MlaVariant.LATENT_MLA and plan.cache_kind == LayerCacheKind.DENSE
        and bool(plan.indexer) and plan.index_kpool == 1 and not plan.mla_do_rope
        and rctx.role != ExecutionRole.DRAFT.value and plan.scope != Scope.DRAFT.value
        and (dcp > 1 or bool(rctx.scenario.moe_comm.multistream_shared_expert))
    )
    aux_stream = DSA_INDEXER_AUX_STREAM if use_aux_stream else ""
    rotate_basis = (
        (
            plan.mla_variant == MlaVariant.LATENT_MLA and plan.cache_kind == LayerCacheKind.DENSE
            and plan.index_kpool == 1 and plan.index_input == IndexInput.HIDDEN
            and geo.width == 128 and geo.dtype not in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}
        )
        or (plan.compress_ratio > 1 and plan.compressor_kind == CompressorKind.WEIGHTED_POOL and plan.index_input != IndexInput.COMPRESSED)
    )

    use_q_normed = q_normed is not None and q_lora > 0
    idx_q_in = q_normed if use_q_normed and q_normed is not None else normed
    idx_q_width = q_lora if use_q_normed else hidden

    def _emit_index_q() -> TensorValue:
        return _emit_dsa_index_q_matmul(
            em, idx_q_in, index_heads=geo.heads, index_dim=geo.width,
            idx_q_width=idx_q_width, act_dtype=rctx.act_dtype, qprof=qprof, stream=aux_stream,
        )

    eff_w_stream = weight_stream if (plan.indexer or plan.owns_index_k or plan.index_query_per_layer) else ""
    if geo.owns_key and plan.index_kpool > 1 and not (plan.index_input == IndexInput.HIDDEN and plan.compress_ratio > 1):
        kp_idx_q = _emit_index_q()
        return _emit_dsa_keypool_branch(
            em, normed=normed, idx_q=kp_idx_q, eff_idx_dt=geo.dtype,
            index_heads=geo.heads, index_dim=geo.width, index_topk=geo.topk,
            index_pool_blocks=geo.pool_blocks, allocator_block=geo.allocator_block, kernel_block=geo.kernel_block,
            scan_lens=geo.scan_lens, idx_spans=geo.spans, effective_kv_lens=geo.kv_lens,
            explain=explain, weight_stream=eff_w_stream,
        )

    idx_k_normed: TensorValue | None = None
    idx_q: TensorValue
    if not geo.owns_key:
        idx_q = _emit_index_q()
        idx_weights = builder.matmul(normed, weight_shape=(geo.heads, hidden), transpose_b=True, name="index_weights", stream=eff_w_stream, capture=cap_decl)
        em.flush()
    elif plan.index_input == IndexInput.HIDDEN and plan.compress_ratio > 1:
        idx_q = _emit_index_q()
        idx_k_normed = _compress_index_keys(em, geo, normed, has_conv_state=has_conv_state)
        idx_weights = builder.matmul(normed, weight_shape=(geo.heads, hidden), transpose_b=True, name="index_weights", stream=eff_w_stream, capture=cap_decl)
        em.flush()
    elif uses_fused_sparse_projections(ctx):
        kw_proj = builder.matmul(normed, weight_shape=(geo.width + geo.heads, hidden), transpose_b=True, name="k_weights_proj", capture=cap_decl)
        idx_k_raw = builder.narrow(kw_proj, axis=1, start=0, length=geo.width)
        idx_weights_raw = builder.narrow(kw_proj, axis=1, start=geo.width, length=geo.heads)
        em.flush()
        if geo.dtype in {DTypeCode.BF16, DTypeCode.FP16} and rctx.act_dtype != DTypeCode.FP32:
            norm_fp32 = builder.norm(idx_k_raw, kind="layernorm", eps=Slot.of(1e-6), has_weight=True, has_norm_bias=True, output_dtype=Slot.of(DTypeCode.FP32), name="index_norm").normed
            em.flush(customize=lambda node: replace(
                node,
                ports=replace(
                    node.ports,
                    tensor_inputs=tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port, dtype=Slot.of(DTypeCode.FP32)) for t in node.ports.tensor_inputs),
                    affine_realizations=(tuple(replace(r, port_name="output", operand_port="", required_dtype=DTypeCode.FP32) for r in node.ports.affine_realizations) if node.ports.affine_realizations else (AffinePortRealization("output", required_dtype=DTypeCode.FP32, accepts_strided=False),)),
                ),
                quant=replace(node.quant, input_dtype=Slot.of(DTypeCode.FP32), output_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32), norm_parameter_dtype=Slot.of(DTypeCode.FP32), norm_weight_dtype=Slot.of(DTypeCode.FP32)),
            ))
            idx_k_normed = builder.materialize_view(norm_fp32, name="index_norm_output", required_dtype=Slot.of(rctx.act_dtype))
            em.flush(customize=lambda node: replace(
                node, ports=replace(node.ports, affine_realizations=tuple(replace(r, port_name="norm", operand_port="" if r.port_name == "norm" else r.port_name) for r in node.ports.affine_realizations)),
            ) if node.ports.affine_realizations else node)
        else:
            idx_k_normed = builder.norm(idx_k_raw, kind="layernorm", eps=Slot.of(1e-6), has_weight=True, has_norm_bias=True, name="index_norm").normed
            em.flush(customize=lambda node: replace(
                node,
                ports=replace(
                    node.ports,
                    tensor_inputs=tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port) for t in node.ports.tensor_inputs),
                    affine_realizations=tuple(replace(r, port_name="output", operand_port="") for r in node.ports.affine_realizations),
                ),
            ) if node.ports.affine_realizations else node)
        idx_q = _emit_index_q()
        idx_weights = builder.materialize_view(idx_weights_raw, name="index_weights")
        em.flush(customize=(lambda node: replace(node, stream=eff_w_stream)) if eff_w_stream else None)
    else:
        idx_q = _emit_index_q()
        k_src = comp_normed if (plan.index_input == IndexInput.COMPRESSED and comp_normed is not None) else normed
        idx_k = builder.matmul(k_src, weight_shape=(geo.width, k_src.layout.shape[-1]), transpose_b=True, name="index_k", capture=cap_decl)
        idx_uses_rmsnorm = plan.compressor_kind == CompressorKind.GATED_RING and plan.index_input == IndexInput.COMPRESSED
        idx_k_normed = builder.norm(idx_k, kind="rmsnorm" if idx_uses_rmsnorm else "layernorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, has_norm_bias=not idx_uses_rmsnorm, name="index_k_norm").normed
        idx_weights = builder.matmul(normed, weight_shape=(geo.heads, hidden), transpose_b=True, name="index_weights", stream=eff_w_stream, capture=cap_decl)
        em.flush()
    return _IndexProjection(
        idx_q, Slot.of(idx_k_normed) if idx_k_normed is not None else EMPTY_SLOT,
        idx_weights, aux_stream, eff_w_stream, rotate_basis,
    )


def _rotate_index_inputs(
    em: MlaPassEmitter, geo: _IndexGeometry, projected: _IndexProjection, rope_dim: int,
) -> _IndexProjection:
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    idx_q, aux_stream, rotate_basis = projected.query, projected.aux_stream, projected.rotate_basis
    idx_k_normed = projected.key.value if projected.key.present else None
    index_rope = plan.qk_rope_head_dim if (plan.mla_do_rope and not plan.mla_use_nope and plan.qk_rope_head_dim > 0) else 0
    unfused_basis_scale = rotate_basis and not uses_fused_sparse_projections(ctx)
    use_partial_rotary = bool(is_mqsmla_plan(plan) and plan.mla_do_rope and rope_dim > 0)
    siso_geoms: tuple[PortFourLayerGeometry, ...] = ()
    if rope_dim > 0 and not use_partial_rotary:
        sincos_4d = rotary_sincos_four_layer_geometry(
            tokens=geo.tokens, rope_dim=rope_dim, dtype=rctx.act_dtype,
            max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
            pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")),
        )
        siso_geoms = (PortFourLayerGeometry(PortName("cos"), "input", sincos_4d), PortFourLayerGeometry(PortName("sin"), "input", sincos_4d))

    def _spec_siso_rope(node: SsaOpSpec, *, rot_heads: int) -> SsaOpSpec:
        if use_partial_rotary:
            return specialize_partial_rotary_node(node, tokens=geo.tokens, heads=rot_heads, head_dim=geo.width, rope_dim=rope_dim, act_dtype=rctx.act_dtype)
        siso_sym = SymbolName("_triton_rope_siso")
        return replace(
            node,
            semantics=Slot.of(RotaryPositionalSemantics("neox_1d", rope_dim, (), "cached_cos_sin_index")),
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(siso_sym)),
            execution=replace(
                node.execution,
                attention=replace(node.execution.attention, rotary_dim=Slot.of(rope_dim)),
                lowering=replace(node.execution.lowering, kernel=Slot.of(SymbolName("_triton_rope")), native_kind=Slot.of(siso_sym)),
            ),
            port_geometries=siso_geoms,
        )

    if plan.index_kpool == 1:
        idx_q_3d = builder.reshape(idx_q, (geo.tokens, geo.heads, geo.width))
        if index_rope > 0:
            em.flush()
            idx_q = builder.native_vector(
                ((PortName("qk"), idx_q_3d),), family=OpFamilyId("rotary"), output_dtype=Slot.of(idx_q.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((geo.tokens, geo.heads, geo.width))),
                name="index_query_rotary", capture=cap_decl,
            )[0]
            em.flush(customize=lambda node: _spec_siso_rope(node, rot_heads=geo.heads) if (rope_dim > 0 and node.op_id == f"{ctx.prefix}.index_query_rotary") else node)
        else:
            idx_q = builder.native_vector(
                ((PortName("x"), idx_q),), family=OpFamilyId("view"), output_dtype=Slot.of(idx_q.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((geo.tokens, geo.heads, geo.width))),
                name="index_q_view",
            )[0]
            em.flush()
        if rotate_basis:
            idx_q_2d = builder.reshape(idx_q, (geo.tokens * geo.heads, geo.width), name="index_query_hadamard_in")
            idx_q_rot_2d = builder.matmul(idx_q_2d, weight_shape=(geo.width, geo.width), transpose_b=True, name="index_query_hadamard", stream=aux_stream, capture=cap_decl)
            em.flush()
            if unfused_basis_scale:
                scale_nc = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.Mul),
                    outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of((geo.tokens * geo.heads, geo.width))),),
                    native_kinds=("Mul",),
                )
                idx_q_rot_2d = builder.native_vector(
                    ((PortName("x"), idx_q_rot_2d),), family=OpFamilyId("elementwise"),
                    output_dtype=Slot.of(rctx.act_dtype), native_call=Slot.of(scale_nc),
                    name="index_query_basis_scale", capture=cap_decl,
                )[0]
                mul_sym = SymbolName("Mul")
                em.flush(customize=lambda node: replace(
                    node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(mul_sym)),
                    quant=replace(node.quant, input_format=Slot.of(rctx.act_dtype), output_format=Slot.of(rctx.act_dtype)),
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(mul_sym))),
                ))
            idx_q = (
                idx_q_rot_2d
                if geo.weighted_index or (unfused_basis_scale and geo.dtype == DTypeCode.INT8)
                else builder.reshape(idx_q_rot_2d, (geo.tokens, geo.heads, geo.width), name="index_query_hadamard_out")
            )
            em.flush()

    if geo.owns_key and idx_k_normed is not None and index_rope > 0 and not (plan.compress_ratio > 1 and plan.index_input == IndexInput.HIDDEN):
        idx_k_normed = builder.native_vector(
            ((PortName("qk"), idx_k_normed),), family=OpFamilyId("rotary"), output_dtype=Slot.of(idx_k_normed.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((geo.tokens, geo.width))), name="index_rotary", capture=cap_decl,
        )[0]
        em.flush(customize=lambda node: _spec_siso_rope(node, rot_heads=1) if (rope_dim > 0 and node.op_id == f"{ctx.prefix}.index_rotary") else node)

    if geo.owns_key and idx_k_normed is not None and rotate_basis and plan.compressor_kind != CompressorKind.WEIGHTED_POOL:
        idx_k_normed = builder.matmul(idx_k_normed, weight_shape=(geo.width, geo.width), transpose_b=True, name="index_key_hadamard", stream=aux_stream, capture=cap_decl)
        em.flush()
    return replace(projected, query=idx_q, key=Slot.of(idx_k_normed) if idx_k_normed is not None else EMPTY_SLOT)


def _select_mx_index(
    em: MlaPassEmitter, geo: _IndexGeometry, projected: _IndexProjection, explain: ExplainAccumulator,
) -> IndexerBuildResult:
    ctx, plan = em.ctx, em.ctx.plan
    idx_k_normed = projected.key.value if projected.key.present else None
    if not (geo.supports_fp8 and plan.compressor_kind == CompressorKind.GATED_RING and plan.index_input == IndexInput.COMPRESSED) or geo.dcp_sharded:
        raise ModelingError("packed_indexer_requires_unsharded_gated_ring")
    mx_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(geo.spans), query_tokens=geo.tokens,
        scanned_rows=max(geo.scan_lens, default=0) // plan.compress_ratio, request_spans=geo.spans,
        index_heads=geo.heads, index_dim=geo.width, topk_items=geo.topk,
        page_size=geo.kernel_block, manager_block_size=geo.allocator_block, compress_ratio=plan.compress_ratio,
        fused_topk=True, causal=not plan.noncausal_attention, s2_splits=1, layout_key="PA_BBND",
        query_dtype=geo.dtype, cache_dtype=geo.dtype, head_weight_dtype=DTypeCode.FP32, output_dtype=DTypeCode.INT32,
    )
    selected = _mx_indexer(em, mx_spec, geo.pool_blocks, projected.query, idx_k_normed, projected.weights, projected.weight_stream)
    explain.add_node(f"op:{selected.producer}", "logical_op", f"L{ctx.layer_idx} grouped indexer",
                     (("index_topk", str(geo.topk)), ("kernel_block_size", str(geo.kernel_block))))
    explain.link("policy:block_geometry", f"op:{selected.producer}", "binds_indexer_block_geometry")
    selected, lengths = _prepare_indexer_indices(em, selected, geo.tokens, geo.topk)
    return IndexerBuildResult(selected, geo.kv_lens, False, geo.pool_blocks, geo.kernel_block,
                              topk_lengths=Slot.of(lengths))


@dataclass(frozen=True, slots=True)
class _IndexOperands:
    """Payloads and explicit descale planes for the selected query and cache writers."""

    query: TensorValue
    key: Slot[TensorValue]
    weights: TensorValue
    weight_dtype: DTypeCode
    query_scale: Slot[TensorValue]
    key_scale: Slot[TensorValue]
    weight_tail: Slot[str]
    triton_int8: bool
    fp8_store: bool


def _quantize_index_inputs(
    em: MlaPassEmitter, geo: _IndexGeometry, projected: _IndexProjection,
) -> _IndexOperands:
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    mla_policy = rctx.scenario.stack_policy_bundle.mla
    idx_q, idx_weights, eff_w_stream = projected.query, projected.weights, projected.weight_stream
    idx_k_normed = projected.key.value if projected.key.present else None
    completed = sum(geo.write_lens)
    pcp = max(1, rctx.scenario.parallel.pcp)
    uses_triton_int8_iqc = bool(
        geo.int8 and mla_policy.int8_kv_requires_kv_view_split and pcp <= 1
        and geo.width == 128 and plan.index_kpool == 1 and plan.cache_kind == LayerCacheKind.DENSE
        and 0 < geo.tokens <= 128 and geo.owns_key and idx_k_normed is not None
    )
    uses_a5_iqc = bool(
        geo.fp8 and geo.supports_fp8
        and plan.index_kpool == 1 and (plan.cache_kind == LayerCacheKind.DENSE or geo.weighted_index)
        and geo.owns_key and idx_k_normed is not None
    )
    idx_scale_stored: TensorValue | None = None
    idx_q_descale: Slot[TensorValue] = EMPTY_SLOT
    dsa_weight_tail_id: str | None = f"{ctx.prefix}.index_weights" if eff_w_stream else None

    def _spec_idx_quant_q(node: SsaOpSpec) -> SsaOpSpec:
        pay = node.logical_outputs[0]
        sc_shape = (pay.shape[0], 1) if len(pay.shape) == 2 else (geo.tokens, geo.heads, 1)
        new_outs = tuple(replace(spec, shape=sc_shape) if spec.name == "activation_scales" else spec for spec in node.logical_outputs)
        sc_dt = next((spec.dtype for spec in node.logical_outputs if spec.name == "activation_scales"), DTypeCode.FP16 if geo.quantized else DTypeCode.FP32)
        tw = replace(node.execution.token_work, expected_rows=Slot.of(float(pay.shape[0]))) if pay.shape else node.execution.token_work
        return replace(
            node, logical_outputs=new_outs,
            quant=replace(node.quant, scale_format=Slot.of(sc_dt), scale_shape=Slot.of(sc_shape), activation_scale_shape=Slot.of(sc_shape)),
            execution=replace(node.execution, token_work=tw),
        )

    def _spec_idx_quant_k(node: SsaOpSpec) -> SsaOpSpec:
        sc_shape_k = (geo.tokens, 1)
        new_k_outs = tuple(replace(spec, dtype=DTypeCode.FP32, shape=sc_shape_k, logical_bytes=geo.tokens * 4) if spec.name == "activation_scales" else spec for spec in node.logical_outputs)
        tw = replace(node.execution.token_work, expected_rows=Slot.of(float(node.logical_outputs[0].shape[0]))) if (node.logical_outputs and node.logical_outputs[0].shape) else node.execution.token_work
        return replace(
            node, logical_outputs=new_k_outs,
            quant=replace(node.quant, scale_format=Slot.of(DTypeCode.FP32), scale_dtype=Slot.of(DTypeCode.FP32), scale_shape=Slot.of(sc_shape_k), activation_scale_shape=Slot.of(sc_shape_k)),
            execution=replace(node.execution, token_work=tw),
        )

    if geo.int8:
        q_quant = builder.dynamic_quant(idx_q, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP16, name="index_query_quantize")
        em.flush(customize=_spec_idx_quant_q)
        cast_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP16), Slot.of(idx_weights.layout.shape)),), native_kinds=("aclnnCast",))
        w_operand = builder.native_vector(inputs=((PortName("x"), idx_weights),), family=OpFamilyId("cast"), native_call=Slot.of(cast_call), name="index_weights_fp16", capture=cap_decl)[0]
        em.flush()
        idx_q_operand, head_w_dt = q_quant.payload, DTypeCode.FP16
        idx_q_descale = Slot.of(q_quant.scale)
        if uses_triton_int8_iqc or uses_a5_iqc:
            idx_k_operand: TensorValue | None = idx_k_normed
        elif idx_k_normed is not None:
            k_quant = builder.dynamic_quant(idx_k_normed, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name="index_key_quantize")
            em.flush(customize=_spec_idx_quant_k)
            idx_k_operand = k_quant.payload
            sc_cast_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP16), Slot.of((geo.tokens, 1))),), native_kinds=("aclnnCast",))
            k_scale_fp16 = builder.native_vector(inputs=((PortName("x"), k_quant.scale),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP16), native_call=Slot.of(sc_cast_call), name="index_scale_cast", capture=cap_decl)[0]
            em.flush(customize=lambda node: replace(node, quant=replace(node.quant, input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP16))))
            idx_scale_stored = builder.cache_store(
                k_scale_fp16, kind="cache_store", cache_kind=Slot.of("index_scale_store"),
                kv_plane_count=Slot.of(1), kv_layout="PA_BBND", row_bytes=Slot.of(2),
                output_dtype=Slot.of(DTypeCode.FP16), name="index_scale_store", capture=cap_decl,
            )
            if geo.weighted_index or geo.candidate_index:
                em.flush(customize=lambda node: _index_plane_scatter(node, valid_rows=Slot.of(completed)))
            else:
                em.flush(customize=lambda node: replace(node, execution=replace(node.execution, attention=replace(node.execution.attention, cache_kind=Slot.of("index_scale_store"), cache_visible=Slot.of(True)))))
        else:
            idx_k_operand = None
    elif geo.fp8 and geo.supports_fp8:
        q_quant = builder.dynamic_quant(idx_q, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP32, name="index_query_quantize")
        em.flush(customize=_spec_idx_quant_q)
        idx_q_descale = Slot.of(q_quant.scale)
        cast_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP32), Slot.of(idx_weights.layout.shape)),), native_kinds=("aclnnCast",))
        w_operand = builder.native_vector(inputs=((PortName("x"), idx_weights),), family=OpFamilyId("cast"), native_call=Slot.of(cast_call), name="index_weights_fp32", stream=eff_w_stream, capture=cap_decl)[0]
        em.flush()
        if eff_w_stream:
            dsa_weight_tail_id = f"{ctx.prefix}.index_weights_fp32"
        idx_q_operand, head_w_dt = q_quant.payload, DTypeCode.FP32
        if uses_a5_iqc or idx_k_normed is None:
            idx_k_operand = idx_k_normed
        else:
            k_quant_fp8 = builder.dynamic_quant(idx_k_normed, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP32, name="index_key_quantize")
            em.flush(customize=specialize_quant_act_node)
            idx_k_operand = k_quant_fp8.payload
    else:
        idx_q_operand, idx_k_operand, w_operand, head_w_dt = idx_q, idx_k_normed, idx_weights, rctx.act_dtype
    return _IndexOperands(
        idx_q_operand, Slot.of(idx_k_operand) if idx_k_operand is not None else EMPTY_SLOT,
        w_operand, head_w_dt, idx_q_descale, Slot.of(idx_scale_stored) if idx_scale_stored is not None else EMPTY_SLOT,
        Slot.of(dsa_weight_tail_id) if dsa_weight_tail_id else EMPTY_SLOT, uses_triton_int8_iqc, uses_a5_iqc,
    )


def _index_store_contract(
    node: SsaOpSpec, em: MlaPassEmitter, geo: _IndexGeometry, operands: _IndexOperands,
    dsa_alias: StateAliasSpec, packed_index: bool,
) -> SsaOpSpec:
    rctx, cap_decl = em.ctx.replica_ctx, em.capture
    completed = sum(geo.write_lens)
    node = replace(node, capture=cap_decl)
    if (geo.weighted_index or geo.candidate_index) and geo.int8:
        return _index_plane_scatter(node, valid_rows=Slot.of(completed))
    if packed_index:
        if not completed:
            return _index_carry(node)
        (source,) = node.ports.tensor_inputs
        slots = TensorGeometry(PortName("slot_mapping"), Slot.of(DTypeCode.INT32), Slot.of((completed,)))
        outputs = node.ports.tensor_outputs
        inputs = (source,)
        declaration = rctx.scenario.stack_profile.packed_indexer_source
        call = NativeCallDeclaration(
            abi_id=Slot.of(declaration.name), native_kinds=(declaration.name,),
            source=Slot.of(declaration), inputs=(*inputs, slots), outputs=outputs,
        )
        node = replace(
            node, ports=replace(node.ports, tensor_inputs=(*inputs, slots), tensor_outputs=outputs,
                                source_views=(*inputs, slots)),
            logical_attrs=replace(node.logical_attrs, source=Slot.of(declaration), source_views=(*inputs, slots)),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, native_implementation=Slot.of(call)),
                attention=replace(node.execution.attention, valid_store_rows=Slot.of(completed)),
            ),
        )
    if operands.triton_int8:
        iqc_sym = SymbolName("_indexer_quant_cache_int8_kernel")
        row_sh, slot_sh, scale_sh = (geo.tokens, geo.width), (geo.tokens,), (geo.tokens, 1)
        (in_g,) = node.ports.tensor_inputs
        slot_g = TensorGeometry(dsa_alias.indexed_by_port.value, Slot.of(DTypeCode.INT32), Slot.of(slot_sh))
        # The kernel scatters into rank-local state. Only the new plane
        # versions have a producer in this step's SSA graph.
        targets = tuple(
            TensorGeometry(
                g.port, g.dtype, g.shape, g.layout, g.storage_bytes,
                data_version=Slot.of(dsa_alias.input_state.version),
            )
            for g in node.ports.tensor_outputs
        )
        nc = NativeCallDeclaration(
            abi_id=Slot.of(iqc_sym.value), native_kinds=(iqc_sym.value,), inputs=(in_g, slot_g, *targets),
            outputs=tuple(replace(g, data_version=Slot.of(dsa_alias.output_state.version)) for g in node.ports.tensor_outputs),
        )
        x_p = TensorPortContract(
            "x", "ND", DTypeCode.BF16, row_sh, row_sh, geo.tokens * geo.width * 2, geo.tokens * geo.width * 2,
            producer_op_id=in_g.producer.value.value, producer_port_name=in_g.producer_port.value.value,
        )
        sl_p = TensorPortContract("slots", "ND", DTypeCode.INT32, slot_sh, slot_sh, geo.tokens * 4, geo.tokens * 4)
        k_p = TensorPortContract("key_cache", "ND", DTypeCode.INT8, row_sh, row_sh, geo.tokens * geo.width, geo.tokens * geo.width)
        sc_p = TensorPortContract("scale_cache", "ND", DTypeCode.FP16, scale_sh, scale_sh, geo.tokens * 2, geo.tokens * 2)
        max_red = ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
        iqc_sem = VectorSemantics(
            ((PortName("x"), x_p), (PortName("slots"), sl_p)),
            (
                VectorTermBinding("x_fp32", "cast", "convert", ("x",), row_sh, DTypeCode.BF16, conversion=Slot.of(CastConversionSpec(DTypeCode.BF16, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW))),
                VectorTermBinding("abs_x", "unary", "abs", ("x_fp32",), row_sh, DTypeCode.FP32),
                VectorTermBinding("abs_max", "reduce", "max", ("abs_x",), row_sh, DTypeCode.FP32, reduction=Slot.of(max_red)),
                VectorTermBinding("scale_fp32", "binary", "div", ("abs_max", 127.0), slot_sh, DTypeCode.FP32),
                VectorTermBinding("scale_bcast", "broadcast", "expand", ("scale_fp32",), row_sh, DTypeCode.FP32),
                VectorTermBinding("normalized", "binary", "div", ("x_fp32", "scale_bcast"), row_sh, DTypeCode.FP32),
                VectorTermBinding("quantized", "cast", "convert", ("normalized",), row_sh, DTypeCode.FP32, conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, DTypeCode.INT8, RoundingMode.RNE, SaturationMode.SATFINITE))),
                VectorTermBinding("scale_fp16", "cast", "convert", ("scale_fp32",), scale_sh, DTypeCode.FP32, conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, DTypeCode.FP16, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW))),
                VectorTermBinding("key_out", "indexed_move", "scatter", ("quantized", "slots"), row_sh, DTypeCode.INT8),
                VectorTermBinding("scale_out", "indexed_move", "scatter", ("scale_fp16", "slots"), scale_sh, DTypeCode.FP16),
            ),
            ((PortName("key_out"), k_p), (PortName("scale_out"), sc_p)),
            independent_rows=geo.tokens,
        )
        return replace(
            node, semantic_kind="indexer_quant_cache",
            semantics=Slot.of(iqc_sem), logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(iqc_sym)),
            ports=replace(node.ports, primary_output=Slot.of(PortName("key_cache")), tensor_inputs=nc.inputs, tensor_outputs=nc.outputs),
            quant=replace(node.quant, payload_dtype=Slot.of(DTypeCode.INT8), scale_format=Slot.of(DTypeCode.FP16), scale_dtype=Slot.of(DTypeCode.FP16), input_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.BF16), slot_dtype=Slot.of(DTypeCode.INT32)),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(iqc_sym), kernel=Slot.of(iqc_sym), native_implementation=Slot.of(nc)), attention=replace(node.execution.attention, cache_epilog=Slot.of(iqc_sym), valid_store_rows=Slot.of(geo.tokens))),
        )
    if operands.fp8_store:
        iqc_sym = SymbolName(node.logical_attrs.source.value.name if packed_index else cann_symbols.IndexerQuantCache)
        kv_p = (KvPortGeometry(PortName("key"), 1, geo.width, DTypeCode.FP8_E4M3, Slot.of(geo.width + 4)),)
        epilogue = iqc_sym if packed_index else SymbolName("IndexerQuantCache")
        return replace(
            node, semantic_kind="indexer_quant_cache",
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(iqc_sym)),
            ports=replace(node.ports, primary_output=Slot.of(PortName("cache")), kv_ports=kv_p),
            quant=replace(node.quant, payload_dtype=Slot.of(DTypeCode.FP8_E4M3), output_format=Slot.of(DTypeCode.FP8_E4M3), scale_format=Slot.of(DTypeCode.FP32), scale_dtype=Slot.of(DTypeCode.FP32), scale_count=Slot.of(1), input_format=Slot.of(DTypeCode.BF16), slot_dtype=Slot.of(DTypeCode.INT32)),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, native_kind=Slot.of(iqc_sym), kernel=Slot.of(epilogue)),
                memory=replace(node.execution.memory, slot_table_bytes=Slot.of(float(completed * 4) if packed_index else 0.0),
                               single_read_single_write=Slot.of(True)),
                attention=replace(node.execution.attention, cache_epilog=Slot.of(epilogue), kv_plane_count=Slot.of(1)),
            ),
        )
    return node


@dataclass(frozen=True, slots=True)
class _IndexCache:
    """Resident index key and scale producers for a local or imported cache."""

    pool: BufferName
    key: TensorValue
    scale: Slot[TensorValue]


def _store_index_planes(
    em: MlaPassEmitter, geo: _IndexGeometry, operands: _IndexOperands,
) -> _IndexCache:
    ctx, builder = em.ctx, em.builder
    plan, rctx = ctx.plan, ctx.replica_ctx
    idx_k_operand = operands.key.value if operands.key.present else None
    idx_scale_stored = operands.key_scale.value if operands.key_scale.present else None
    completed = sum(geo.write_lens)
    if geo.owns_key and idx_k_operand is not None:
        dsa_state_id = StateHandleId(f"{ctx.prefix}.dsa_index")
        builder.declare_state(dsa_state_id, "dsa_index", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
        idx_pool_id = BufferName(f"{ctx.prefix}.dsa_index_pool")
        dsa_alias = builder.advance_state_alias(
            dsa_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool_id),
            indexed_by_port=Slot.of(PortName("slots")) if operands.triton_int8 else EMPTY_SLOT,
        )
        packed_index = geo.weighted_index and operands.fp8_store
        page_width = geo.width + 4 if packed_index else geo.width
        idx_write_geom = make_paged_kv_geom(
            seq_lens=geo.write_lens, num_blocks=geo.pool_blocks, block_size=geo.kernel_block, head_dim=page_width,
            dtype=DTypeCode.UINT8 if packed_index else geo.dtype, pool_id=idx_pool_id, access_mode="write",
        )
        store_ctrl = (NodeId(idx_scale_stored.producer),) if idx_scale_stored is not None else ()
        planes: tuple[CompressedCachePlaneSpec, ...] = ()
        if operands.triton_int8:
            planes = (
                CompressedCachePlaneSpec(PortName("key_cache"), DTypeCode.INT8, (geo.width,)),
                CompressedCachePlaneSpec(PortName("scale_cache"), DTypeCode.FP16, (1,)),
            )
        elif operands.fp8_store:
            # The writer addresses bytes, while the indexer consumes FP8 keys.
            planes = (CompressedCachePlaneSpec(PortName("cache"), DTypeCode.FP8_E4M3, (page_width,)),)
        # The packed-page epilogue sees only the compact prefix returned by
        # the compressor. The two-plane scatter still runs on masked slots.
        store_operand = (
            builder.narrow(idx_k_operand, axis=0, start=0, length=completed)
            if packed_index and completed != geo.tokens else idx_k_operand
        )
        stored_planes = builder.cache_store_multi(
            store_operand, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
            compressed_planes=planes,
            port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_write_geom),),
            state_aliases=(dsa_alias,), control_deps=store_ctrl, name="index_cache_store",
        )
        if operands.triton_int8:
            idx_stored, idx_scale_stored = stored_planes
        else:
            (idx_stored,) = stored_planes
        em.flush(customize=lambda node: _index_store_contract(node, em, geo, operands, dsa_alias, packed_index))
    else:
        ik_stage = owner_stage_for_layer(rctx, ctx.stage, plan.index_k_owner_layer_id)
        owner_id = plan.index_k_owner_layer_id
        owner_prefix = f"s{ik_stage}.l{owner_id}"
        idx_pool_id = BufferName(f"{owner_prefix}.dsa_index_pool")
        owner_store_id = NodeId(f"{owner_prefix}.index_cache_store")
        if geo.candidate_index:
            scale_store = NodeId(f"{owner_prefix}.index_scale_store")
            if ik_stage != ctx.stage:
                start = sum(rctx.scenario.parallel.pp_layer_partition[:ctx.stage])
                idx_pool_id = BufferName(f"s{ctx.stage}.l{owner_id}.dsa_index_pool")
                owner_store_id = NodeId(f"s{ctx.stage}.l{start}.index_k_{owner_id}_import")
                scale_store = NodeId(f"s{ctx.stage}.l{start}.index_scale_{owner_id}_import")
            idx_scale_stored = builder.input("key_scale", (geo.tokens, 1), DTypeCode.FP16, producer=scale_store)
        idx_stored = builder.input("index_cache", (geo.tokens, geo.width), geo.dtype, producer=owner_store_id, port=PortName("output"))
        em.flush()
    return _IndexCache(idx_pool_id, idx_stored, Slot.of(idx_scale_stored) if idx_scale_stored is not None else EMPTY_SLOT)


def _select_sharded_index(
    em: MlaPassEmitter, geo: _IndexGeometry, operands: _IndexOperands, cache: _IndexCache,
    idx_spec: SparseIndexerKernelSpec, finish: Callable[[SsaOpSpec], SsaOpSpec],
) -> tuple[TensorValue, tuple[PortFourLayerGeometry, ...]]:
    """Sort and merge the local candidates in tiles across the DCP group."""
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    dcp = ctx.replica_ctx.scenario.parallel.dcp
    idx_scale_stored = cache.scale.value if cache.scale.present else None
    sharded_score_dt = DTypeCode.BF16 if geo.quantized else DTypeCode.FP32
    topk_reads: tuple[PortFourLayerGeometry, ...] = ()
    dcp_inputs: tuple[tuple[PortName, TensorValue], ...]
    if geo.int8:
        if idx_scale_stored is None:
            raise ModelingError("dcp_int8_indexer_missing_key_scale")
        dcp_q = builder.reshape(operands.query, (geo.tokens, geo.heads, geo.width))
        dcp_inputs = (
            (PortName("q_descale"), builder.reshape(operands.query_scale.value, (geo.tokens, geo.heads, 1))),
            (PortName("w"), operands.weights),
            (PortName("k"), builder.reshape(cache.key, (geo.tokens, 1, geo.width))),
            (PortName("k_descale"), builder.reshape(idx_scale_stored, (geo.tokens, 1, 1))),
        )
    elif geo.quantized:
        dcp_q = builder.reshape(operands.query, (geo.tokens * geo.heads, geo.width))
        dcp_inputs = ((PortName("w"), operands.weights), (PortName("k"), cache.key))
    else:
        dcp_q = operands.query
        dcp_inputs = ((PortName("k"), cache.key), (PortName("weights"), operands.weights))
    local_topk, local_scores = builder.sparse_indexer(
        dcp_q, spec=idx_spec, return_values=True, values_dtype=sharded_score_dt,
        output_ports=Slot.of((PortName("sparse_indices") if geo.fp8 else _DCP_INDICES, _DCP_SCORES)),
        extra_inputs=dcp_inputs,
        name="indexer", accepts_strided=True, capture=cap_decl,
    )
    em.flush(customize=finish)
    r_tile = sharded_indexer_tile_rows(dcp, geo.topk)
    cand_tiles = sharded_candidate_allgather_tiles(geo.tokens, dcp, geo.topk)
    presorted = geo.topk == SHARDED_FUSED_SORT_TOPK
    sort_sequence: tuple[str, ...] = ("Sort", "GatherElements") if geo.supports_fp8 else ("Sort", "Cast", "GatherElementsV2")
    merge_kerns = ("_merge_owner_prefix",) if presorted else (
        ("_unpack_candidates",) + sort_sequence * 2 + ("_select_local_candidates",)
    )
    topk_out = local_topk
    for tile_idx in range(cand_tiles):
        row_start = tile_idx * r_tile
        tile_rows = min(r_tile, geo.tokens - row_start)
        tile_sh = (tile_rows, geo.topk)
        suffix = "" if tile_idx == 0 else f"_t{tile_idx}"
        tile_ctrl = (topk_out.producer,) if tile_idx > 0 else ()
        tile_fused = presorted and sharded_fused_sort_eligible(world_size=dcp, topk=geo.topk, rows=tile_rows)
        tile_indices, tile_scores = local_topk, local_scores
        if cand_tiles > 1:
            tile_indices = builder.narrow(local_topk, axis=0, start=row_start, length=tile_rows)
            tile_scores = builder.narrow(local_scores, axis=0, start=row_start, length=tile_rows)
        pack_inputs = ((_DCP_INDICES, tile_indices), (_DCP_SCORES, tile_scores))
        pack_kinds: tuple[str, ...] = ()
        if presorted and not tile_fused:
            keys, values = _emit_sharded_vector(
                em, name=f"candidate_sort_prepare{suffix}", family=OpFamilyId("elementwise"),
                kernel="_prepare_local_sort_inputs", inputs=pack_inputs, control_deps=tile_ctrl,
                primary=TensorGeometry(PortName("keys"), Slot.of(DTypeCode.FP32), Slot.of(tile_sh)),
                extra_outputs=(TensorGeometry(PortName("values"), Slot.of(DTypeCode.FP32), Slot.of(tile_sh)),),
            )
            sorted_ids, gathered_scores = _emit_sharded_sort_gather_stage(
                em, sort_in=keys, gather_values=values, is_a5=geo.supports_fp8,
                sort_name=f"candidate_sort_ids{suffix}", cast_name=f"candidate_sort_cast{suffix}",
                gather_name=f"candidate_gather_scores{suffix}",
            )
            sorted_scores, gathered_ids = _emit_sharded_sort_gather_stage(
                em, sort_in=gathered_scores, gather_values=sorted_ids, is_a5=geo.supports_fp8,
                sort_name=f"candidate_sort_scores{suffix}", cast_name=f"candidate_sort_cast_scores{suffix}",
                gather_name=f"candidate_gather_ids{suffix}",
            )
            pack_inputs = ((PortName("x"), gathered_ids), (PortName("scores"), sorted_scores))
            pack_kinds = ("_prepare_local_sort_inputs", *sort_sequence, *sort_sequence, "_pack_candidates")
            tile_ctrl = ()
        (packed,) = _emit_sharded_vector(
            em, name=f"candidate_pack{suffix}", family=OpFamilyId("elementwise"),
            kernel="_pack_sorted_candidates" if tile_fused else "_pack_candidates",
            inputs=pack_inputs, native_kinds=pack_kinds, fused_sort=tile_fused, control_deps=tile_ctrl,
            primary=TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((*tile_sh, 2))),
        )
        gather_in_4d = builder.reshape(packed, (1, tile_rows, geo.topk, 2))
        gathered_val = builder.collective(
            gather_in_4d, kind="allgather", axis="cp", group_size=dcp, dim=0,
            name=f"candidate_gather{suffix}", stream="cp_comm_stream", capture=cap_decl,
        )
        wire_b = float(tile_rows * geo.topk * 8 * max(0, dcp - 1))

        def _custom_cand_gather(node: SsaOpSpec, *, wb: float = wire_b, gid: str = f"{ctx.prefix}.candidate_gather{suffix}") -> SsaOpSpec:
            return replace(node, sharding=replace(node.sharding, comm_group_size=Slot.of(dcp), dcp_degree=Slot.of(dcp), wire_bytes=Slot.of(wb))) if node.op_id == gid else node

        em.flush(customize=_custom_cand_gather)
        merge_route: CandidateMergeRoute = "full_sort" if not presorted else ("empty_local" if max(geo.scan_lens, default=0) <= 0 else "owner_prefix")
        merge_geom = CandidateMergeParams(tile_rows, geo.topk, dcp, merge_route, not geo.supports_fp8)
        if cand_tiles > 1:
            topk_out = _emit_tiled_candidate_merge(
                em, name=f"candidate_merge{suffix}", gathered=gathered_val, params=merge_geom,
                previous=topk_out if tile_idx else None, native_kinds=merge_kerns, fused_sort=tile_fused,
            )
        else:
            (topk_out,) = _emit_sharded_vector(
                em, name=f"candidate_merge{suffix}", family=OpFamilyId("topk"),
                kernel=merge_kerns[0], native_kinds=merge_kerns, fused_sort=tile_fused,
                inputs=((PortName("x"), gathered_val),), merge_params=Slot.of(merge_geom),
                primary=TensorGeometry(_DCP_INDICES, Slot.of(DTypeCode.INT32), Slot.of(tile_sh)),
            )
    if cand_tiles > 1:
        storage_shape = Slot.of((geo.tokens, 1, geo.topk))
        topk_reads = (PortFourLayerGeometry(PortName("topk_indices"), "input", dense_four_layer_geometry(
            topk_out.layout.shape, topk_out.dtype, abi_view_dims=storage_shape,
            pool_dims=storage_shape, pool_id=Slot.of(BufferName(topk_out.storage)),
        )),)
    return topk_out, topk_reads


def _select_index_rows(
    em: MlaPassEmitter, geo: _IndexGeometry, operands: _IndexOperands,
    cache: _IndexCache, explain: ExplainAccumulator,
) -> IndexerBuildResult:
    """Bind the exact scan extent and dispatch a single indexer implementation."""
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    plan, rctx = ctx.plan, ctx.replica_ctx
    dcp = rctx.scenario.parallel.dcp
    idx_scale_stored = cache.scale.value if cache.scale.present else None
    dsa_weight_tail_id = operands.weight_tail.value if operands.weight_tail.present else None
    model_idx_dtype = rctx.model.quant.value.index_dtype.strip().lower() if (rctx.model.quant.present and rctx.model.quant.value.index_dtype) else ""
    model_idx_scale = rctx.model.quant.value.index_scale_dtype.strip().lower() if (rctx.model.quant.present and rctx.model.quant.value.index_scale_dtype) else ""
    idx_scale_str = model_idx_scale or ("fp16" if geo.int8 else "")
    use_complete_qli_v2 = bool(
        geo.int8 and not geo.dcp_sharded and plan.index_kpool == 1 and not plan.candidate_filter
        and geo.width == 128 and geo.heads == 64 and geo.topk <= 2048
        and 1 <= plan.compress_ratio <= 128 and (plan.compress_ratio & (plan.compress_ratio - 1)) == 0
        and idx_scale_str == DTypeCode.FP16 and (not model_idx_dtype or model_idx_dtype == DTypeCode.INT8) and (not model_idx_scale or model_idx_scale == DTypeCode.FP16)
    )
    idx_spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(geo.spans), query_tokens=geo.tokens,
        scanned_rows=max(geo.scan_lens, default=0), index_heads=geo.heads, index_dim=geo.width,
        page_size=geo.kernel_block, manager_block_size=geo.allocator_block, topk_items=geo.topk,
        fused_topk=True, causal=not plan.noncausal_attention, compress_ratio=max(1, plan.compress_ratio),
        s2_splits=dcp if geo.dcp_sharded else 1, request_spans=geo.spans,
        query_dtype=operands.query.dtype, cache_dtype=geo.dtype, head_weight_dtype=operands.weight_dtype,
        output_dtype=DTypeCode.INT32, return_values=geo.dcp_sharded or use_complete_qli_v2,
    )
    read_lens = tuple(length // plan.compress_ratio for length in geo.scan_lens) if geo.weighted_index or geo.candidate_index else geo.scan_lens
    idx_read_geom = make_paged_kv_geom(
        seq_lens=read_lens, num_blocks=geo.pool_blocks, block_size=geo.kernel_block,
        head_dim=geo.width + 4 if geo.weighted_index and operands.fp8_store else geo.width, dtype=geo.dtype,
        pool_id=cache.pool, access_mode="read",
    )
    idx_second, idx_third = (operands.weights, (PortName("k"), cache.key)) if geo.quantized else (cache.key, (PortName("weights"), operands.weights))
    aux_tails = em.indexer_tails

    def _finish_main_indexer(node: SsaOpSpec) -> SsaOpSpec:
        if node.op_id != f"{ctx.prefix}.indexer":
            return node
        updated = _specialize_indexer_node(
            node, tokens=geo.tokens, index_heads=geo.heads, index_dim=geo.width, index_topk=geo.topk,
            is_quant_indexer=geo.quantized, use_complete_qli_v2=use_complete_qli_v2, is_dcp_sharded=geo.dcp_sharded,
            idx_read_geom=idx_read_geom,
        )
        pairs = idx_spec.visible_pairs()
        if pairs > 0 and not idx_spec.pool_indexer.present:
            if idx_spec.query_dtype not in _INDEXER_AIC_PRECISION_MAP:
                raise ModelingError(f"unsupported_indexer_query_dtype:{idx_spec.query_dtype}")
            rw = ResourceWorkTerms(aic_flops=((_INDEXER_AIC_PRECISION_MAP[idx_spec.query_dtype], float(2 * pairs * geo.heads * geo.width)),))
            updated = replace(updated, execution=replace(updated.execution, lowering=replace(updated.execution.lowering, resource_work=Slot.of(rw))))
        return attach_control_edges(updated, aux_tails) if aux_tails else updated

    topk_reads: tuple[PortFourLayerGeometry, ...] = ()
    if geo.dcp_sharded:
        topk_out, topk_reads = _select_sharded_index(em, geo, operands, cache, idx_spec, _finish_main_indexer)
    elif geo.candidate_index:
        if not operands.query_scale.present or idx_scale_stored is None:
            raise ModelingError("candidate_indexer_requires_both_descales")
        idx_spec = replace(idx_spec, scanned_rows=max(read_lens, default=0), return_values=False)
        topk_out = _candidate_page_indexer(
            em, idx_spec, idx_read_geom, operands.query, cache.key, operands.weights,
            operands.query_scale.value, idx_scale_stored, aux_tails,
        )
    elif geo.weighted_index:
        if not operands.query_scale.present:
            raise ModelingError("weighted_indexer_requires_query_scale")
        idx_spec = replace(
            idx_spec, scanned_rows=max(geo.scan_lens, default=0) // plan.compress_ratio,
            return_values=True, quant_v2_vector_reduction=geo.supports_fp8,
        )
        if not geo.supports_fp8:
            idx_spec = replace(idx_spec, quant_v2_reduction=Slot.of(_weighted_pool_reduction(idx_spec)))
        topk_out = _emit_weighted_pool_indexer(
            em, idx_spec, idx_read_geom, operands.query, cache.key, operands.weights,
            operands.query_scale.value, idx_scale_stored, aux_tails,
        )
    elif use_complete_qli_v2:
        topk_out, _v2_scores = builder.sparse_indexer(operands.query, idx_second, kind="indexer", spec=idx_spec, return_values=True, extra_inputs=(idx_third,), name="indexer", accepts_strided=True, capture=cap_decl)
        em.flush(customize=_finish_main_indexer)
    else:
        topk_out = builder.sparse_indexer(operands.query, idx_second, kind="indexer", spec=idx_spec, extra_inputs=(idx_third,), name="indexer", accepts_strided=True, capture=cap_decl)
        em.flush(customize=_finish_main_indexer)

    indexer_op = f"{ctx.prefix}.indexer"
    explain.add_node(
        f"op:{indexer_op}", "logical_op", f"L{ctx.layer_idx} DSA lightning indexer",
        (("index_topk", str(geo.topk)), ("allocator_block_size", str(geo.allocator_block)), ("kernel_block_size", str(geo.kernel_block)), ("sfa_dcp_sharded", str(geo.dcp_sharded))),
    )
    explain.link("policy:block_geometry", f"op:{indexer_op}", "binds_indexer_block_geometry")
    if geo.dcp_sharded:
        explain.link("policy:parallel", f"op:{indexer_op}", "shards_indexer_across_dcp")
    topk_lengths: Slot[TensorValue] = EMPTY_SLOT
    if is_mqsmla_plan(plan) and plan.index_input == IndexInput.COMPRESSED and plan.owns_topk:
        topk_out, lengths = _prepare_indexer_indices(em, topk_out, geo.tokens, geo.topk)
        topk_lengths = Slot.of(lengths)
    return IndexerBuildResult(
        topk_indices=topk_out, effective_kv_lens=geo.kv_lens, is_dcp_sharded=geo.dcp_sharded,
        index_pool_blocks=geo.pool_blocks, index_block_size=geo.kernel_block,
        shared_read_geometries=topk_reads,
        dsa_weight_tail_id=dsa_weight_tail_id,
        topk_lengths=topk_lengths,
    )


def emit_dsa_indexer_subgraph(
    em: MlaPassEmitter,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    q_normed: TensorValue | None,
    qprof: MlaQuantProfile,
    rope_dim: int,
    explain: ExplainAccumulator,
    comp_normed: TensorValue | None = None,
    has_conv_state: bool = False,
    weight_stream: str = "",
) -> IndexerBuildResult:
    """Emit DSA projection, state writes, selection and any DCP exchange in SSA order."""
    geo = _resolve_index_geometry(ctx)
    if isinstance(geo, IndexerBuildResult):
        return geo
    shared = _shared_index_results(em, geo, normed)
    if shared.present:
        return shared.value
    projected = _project_index_inputs(
        em, geo, normed, q_normed, qprof, comp_normed, has_conv_state, weight_stream, explain,
    )
    if isinstance(projected, IndexerBuildResult):
        return projected
    rotated = _rotate_index_inputs(em, geo, projected, rope_dim)
    if geo.dtype == DTypeCode.MXFP4:
        return _select_mx_index(em, geo, rotated, explain)
    operands = _quantize_index_inputs(em, geo, rotated)
    cache = _store_index_planes(em, geo, operands)
    return _select_index_rows(em, geo, operands, cache, explain)


__all__ = (
    "MlaFaQuantMode", "MlaKvLayout", "emit_shared_cache_imports", "emit_mtp_keypool",
    "CompressedCacheResult", "IndexerBuildResult", "MlaPassEmitter", "MlaPrologMode", "MlaQuantProfile",
    "attach_control_edges", "build_mla_prolog_port_geometries", "build_mlapo_native_call_4d",
    "emit_dsa_indexer_subgraph", "emit_mqsmla_dual_bank_cache", "emit_turboquant_multi_plane_cache",
    "is_mqsmla_plan", "is_sparse_mla_plan", "make_paged_kv_geom",
    "prolog_cache_mode", "prolog_native_symbol", "prolog_query_quant_mode",
    "resolve_effective_index_dtype", "resolve_effective_kv_lens", "resolve_mla_linear_quant_profile",
    "resolve_mla_prolog_mode", "resolve_mla_quant_profile", "specialize_partial_rotary_node",
    "specialize_quant_act_node", "specialize_quant_gemm_node", "use_explicit_quant_gemm",
    "uses_fused_sparse_projections", "validate_mla_ngp_contracts",
)
