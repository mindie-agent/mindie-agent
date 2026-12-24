# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Draft context projection, paged storage and MLA writer contracts.

[Role] Build context banks and expose their written rows to draft attention.
[Invariants] Context and query writes advance a common per-layer state clock.
  Each staging sequence owns its own pages, including a partial final page.
[Timeouts & Locks] Pure in-memory construction.
[Side-Effect Policy] Append SSA nodes and advance caller-owned version counters.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.draft import (
    draft_quant,
)
from mindie_agent.sim.catalog.quant import apply_layer_quant_override
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    MlaParams,
    MlaPrologParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
)
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    KvPortGeometry,
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import CacheKind, StateObligationPlane
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import VectorTermBinding
from mindie_agent.sim.ir.tensor_geometry import (
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaNodeContractSpec,
    SsaOpSpec,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import (
    DraftKind,
    DraftSpec,
    LayerPlan,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .attn_mla_cache import (
    _MQSMLA_WINDOW_GROUP,
    _specialize_mqsmla_store_node,
    resolve_mla_quant_profile,
    specialize_quant_act_node,
    specialize_quant_gemm_node,
)
from .attn_mla_indexer import build_mla_prolog_port_geometries
from .common import (
    ReplicaBuildContext,
    make_op_family,
    resolve_dtype_code,
    tensor_bytes,
)
from .modes import (
    AttentionQuant,
    MlaPrologMode,
    OpKind,
)
from .quantization import DtypeAlias, QuantPreset, QuantSource
from .speculation_verify import (
    SpeculativeExecutionPlan,
    build_draft_capture_declaration,
)
from .spmd import (
    bind_auxiliary_caller,
    materialized_draft_features,
)

_MXFP8_QFA_TOKENS: frozenset[str] = frozenset({QuantPreset.MXFP8, DtypeAlias.MX_FP8, DtypeAlias.MXFP8_E4M3, QuantPreset.QFA, QuantPreset.MXFP8_QFA})


def _with_draft_expected_rows(node: SsaOpSpec) -> SsaOpSpec:
    """Stamp explicit ``expected_rows`` on draft compute/quant ops so capture geometry preserves row shapes."""
    if (
        not node.execution.token_work.expected_rows.present
        and node.logical_outputs
        and node.logical_outputs[0].shape
        and node.semantic_kind in {OpKind.GEMM, OpKind.GROUPED_GEMM, OpKind.QUANTIZE, OpKind.NORM, OpKind.ADD_RMSNORM, OpKind.ELEMENTWISE, OpKind.MLA_PROLOG}
    ):
        rows = float(node.logical_outputs[0].shape[0])
        return replace(
            node,
            execution=replace(node.execution, token_work=replace(node.execution.token_work, expected_rows=Slot.of(rows))),
        )
    return node


class DraftPassEmitter:
    """Append-only single-pass SSA emitter finalizing draft/spec ops at emission time."""

    def __init__(self, builder: LogicalGraphBuilder, *, stage: int, requests: tuple[str, ...], layer_idx: int) -> None:
        self.builder = builder
        self.stage = stage
        self.requests = requests
        self.layer_idx = layer_idx
        self._cursor = 0
        self._nodes: list[LogicalOpNode] = []

    def flush(
        self,
        customize: Callable[[SsaOpSpec], SsaOpSpec] | None = None,
        *,
        stamp_rows: bool = True,
        native_layer: Slot[int] = EMPTY_SLOT,
    ) -> None:
        """Specialize only the newly requested draft primitives, before publication."""
        def configure(spec: SsaOpSpec) -> SsaOpSpec:
            draft = customize(spec) if customize is not None else spec
            return _with_draft_expected_rows(draft) if stamp_rows else draft

        emitted = self.builder.emit_logical_nodes(
            stage=self.stage, requests=self.requests, layer_idx=native_layer.value_or(self.layer_idx), phase="draft",
            start=self._cursor, configure=configure,
        )
        self._nodes.extend(emitted)
        self._cursor += len(emitted)

    def extend(self, nodes: tuple[LogicalOpNode, ...]) -> None:
        """Append a completed subgraph at the current SSA boundary."""
        self.flush()
        self._nodes.extend(nodes)

    def nodes(self, *, stamp_rows: bool = True) -> tuple[LogicalOpNode, ...]:
        self.flush(stamp_rows=stamp_rows)
        return tuple(self._nodes)


def store_fused_gqa_rows(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, layer: int, version: int, lengths: tuple[int, ...],
    key: TensorValue, value: TensorValue, *, name: str, capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue]:
    """Commit the two independent GQA planes at the same layer version."""
    b = em.builder
    rows, heads, width = key.layout.shape
    if key.layout.shape != value.layout.shape or key.dtype != value.dtype or sum(lengths) != rows:
        raise ModelingError(f"draft_kv_bank_shape_mismatch:{layer}")
    planes: tuple[StateObligationPlane, ...] = ("kv_k", "kv_v")
    aliases: list[StateAliasSpec] = []
    writes: list[PortFourLayerGeometry] = []
    for plane, port in zip(planes, ("kv_cache_k", "kv_cache_v"), strict=True):
        state = StateHandleId(f"draft.s{ctx.stage}.l{layer}.{plane}")
        pool = Slot.of(BufferName(f"draft.l{layer}.{plane}"))
        b.declare_state(state, plane, initial_version=version, native_layer_id=Slot.of(layer))
        aliases.append(b.advance_state_alias(state, alias_kind="paged_slot_scatter", backing_pool_id=pool))
        writes.append(PortFourLayerGeometry(PortName(port), "inout", paged_kv_four_layer_geometry(
            seq_lens=lengths, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size,
            kv_heads=heads, head_dim=width, dtype=key.dtype, access_mode="write", pool_id=pool,
        )))
    stored_k, stored_v = b.cache_store_multi(
        key, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(2),
        kv_layout="ND", extra_inputs=((PortName("value"), value),),
        extra_outputs=(TensorGeometry(PortName("out_v"), Slot.of(value.dtype), Slot.of(value.layout.shape)),),
        row_bytes=Slot.of(tensor_bytes((2, heads, width), key.dtype)), port_geometries=writes, state_aliases=aliases,
        name=name,
    )
    b.configure_node(stored_k, SsaNodeContractSpec(
        logical_attrs=Slot.of(LogicalOpAttributes(state_obligation_planes=planes)),
        ports=Slot.of(OpPortContract(kv_ports=tuple(
            KvPortGeometry(PortName(role), heads, width, key.dtype) for role in ("key", "value")
        ))),
    ))
    em.flush(customize=lambda n: replace(n, capture=capture), native_layer=Slot.of(layer))
    return stored_k, stored_v


def _copy_context_keys(
    em: DraftPassEmitter, key: TensorValue, layer: int, layers: int, pool: NodeId,
    capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Write one all_k_normed[layer] slice before viewing the shared destination."""
    rows, heads, width = key.layout.shape
    size = float(tensor_bytes(key.layout.shape, key.dtype))
    work = ResourceWorkTerms(
        mte2_aiv_bytes=size, mte3_bytes=size, hbm_read_bytes=size, hbm_write_bytes=size,
    )
    out, = em.builder.native_vector(
        ((PortName("keys"), key),), family=make_op_family("tensor_copy"), output_dtype=Slot.of(key.dtype),
        output_layout=Slot.of(TensorLayout.contiguous(key.layout.shape)), capture=capture,
        name=f"context_kv{layer}.k_copy",
    )
    layout = TensorLayoutDeclaration(
        shape=Slot.of(key.layout.shape), storage_shape=Slot.of((layers * rows, heads, width)),
        offset=layer * rows * heads * width,
    )
    em.flush(customize=lambda node: replace(
        node, quant_role="tensor_copy",
        ports=replace(node.ports, target_layout=Slot.of(layout), materialized=Slot.of(True),
                      source_layout=Slot.of(TensorLayoutDeclaration(shape=layout.shape, storage_shape=layout.shape))),
        execution=replace(
            node.execution, lowering=replace(node.execution.lowering, resource_work=Slot.of(work)),
            operands=Slot.of(OperandExecutionDeclaration(target_output=Slot.of(PortName(pool.value)))),
        ),
    ), native_layer=Slot.of(layer))
    return out


def _emit_fused_context_kv(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    normalized: TensorValue, lengths: tuple[int, ...], versions: list[int], capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[NodeId, ...]:
    """Project one [T,L,2,H,D] bank, normalize each K and rotate [L*T,H,D] once."""
    b = em.builder
    tp, layers = ctx.scenario.parallel.tp, len(draft.layer_plans)
    rows, hidden = normalized.layout.shape
    kv_heads, width = draft.num_kv_heads, draft.head_dim
    if (not layers or layers != draft.layers or not width or not kv_heads
            or (max(kv_heads, tp) % min(kv_heads, tp))):
        raise ModelingError(f"invalid_fused_gqa_bank:{layers}:{kv_heads}:{width}:{tp}")
    local = max(1, kv_heads // tp)
    projected = b.matmul(
        normalized, weight_shape=(2 * layers * local * width, hidden), transpose_b=True,
        name="context_kv_bank", capture=capture,
    )
    em.flush(stamp_rows=False)
    # Record the rank-five alias so the affine proof can match each
    # source stride to the corresponding producer axis before transposing.
    bank, = b.native_vector(
        ((PortName("x"), projected),), family=OpFamilyId("view"), output_dtype=Slot.of(projected.dtype),
        output_layout=Slot.of(TensorLayout.contiguous((rows, layers, 2, local, width))), name="context_kv_view",
    )
    em.flush(stamp_rows=False)
    bank = b.materialize_view(b.permute(bank, (2, 1, 0, 3, 4)), name="context_kv_transpose")
    em.flush(stamp_rows=False)
    keys, values = (
        b.reshape(b.narrow(bank, axis=0, start=i, length=1), (layers, rows, local, width)) for i in range(2)
    )
    normed: list[tuple[PortName, TensorValue]] = []
    pool = NodeId(f"{projected.producer}.all_k_normed")
    for idx, layer in enumerate(draft.layer_plans):
        mode, dtype = resolve_draft_gqa_kv_quant(ctx, layer, draft)
        if mode != AttentionQuant.NONE.value or dtype != normalized.dtype or (layer.num_kv_heads, layer.head_dim) != (kv_heads, width):
            raise ModelingError(f"fused_gqa_context_projection_incompatible:{idx}:{mode}:{dtype}")
        k = b.reshape(b.narrow(keys, axis=0, start=idx, length=1), (rows, local, width))
        if layer.qk_norm:
            k = b.norm(k, kind="rmsnorm", eps=Slot.of(ctx.model.norm_eps), has_weight=True,
                       name=f"context_kv{idx}.k_norm", capture=capture).normed
            em.flush(native_layer=Slot.of(idx))
        normed.append((PortName(f"layer{idx}"), _copy_context_keys(em, k, idx, layers, pool, capture)))
    # The per-layer K destinations occupy consecutive slices of all_k_normed.
    flat = draft_buffer_view(
        em, "keys", (layers * rows, local, width), normalized.dtype, tuple(normed),
        pool=Slot.of(pool), name="context_k_view",
    )
    coeff = rotary_sincos_four_layer_geometry(
        tokens=rows * layers, rope_dim=width, dtype=normalized.dtype,
        max_positions=Slot.of(plan.draft_max_model_len or ctx.scenario.capacity.max_model_len),
        pool_id=Slot.of(BufferName("draft.context.rope_sincos_pool")),
    )
    rotated, = b.rotary(
        flat, rope_dim=width, name="context_k_rope",
        port_geometries=tuple(PortFourLayerGeometry(PortName(p), "input", coeff) for p in ("cos", "sin")),
    )
    em.flush(stamp_rows=False)
    ready: list[NodeId] = []
    for idx in range(layers):
        ver = versions[idx]
        key = b.narrow(rotated, axis=0, start=idx * rows, length=rows)
        value = b.reshape(b.narrow(values, axis=0, start=idx, length=1), (rows, local, width))
        stored, _ = store_fused_gqa_rows(
            em, ctx, idx, ver, lengths, key, value, name=f"context_kv{idx}.kv_scatter",
            capture=build_draft_capture_declaration(ctx.step, rows, idx, draft_enforce_eager=plan.draft_enforce_eager),
        )
        versions[idx] = ver + 1
        ready.append(NodeId(stored.producer))
    return tuple(ready)


def advance_mla_cache(
    builder: LogicalGraphBuilder, stage: int, layer: int, version: int, *, window: bool,
) -> StateAliasSpec:
    """Context and query writers advance the same per-layer cache plane and pool."""
    plane: StateObligationPlane = "local_window_kv" if window else "kv_latent"
    sid = StateHandleId(f"draft.s{stage}.l{layer}.{plane}")
    pool = BufferName(f"draft.l{layer}.{'mqsmla_window_pool' if window else 'mla_kv_pool'}")
    builder.declare_state(sid, plane, initial_version=version, native_layer_id=Slot.of(layer))
    return builder.advance_state_alias(sid, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(pool))


def shared_mx_block(ctx: ReplicaBuildContext, draft: DraftSpec, layer: LayerPlan) -> bool:
    """Use the shared checkpoint only for a declared, anchor-sampled MX block."""
    return (
        draft.kind == DraftKind.DSPARK and draft.uses_shared_compressed_context_kv
        and draft.sample_from_anchor.value_or(False) and not draft.independent_context and not draft.weight_category
        and layer.uses_latent_mqa and layer.o_groups > 0 and layer.o_lora_rank > 0
        and ctx.model.quant.present and ctx.scenario.stack_policy_bundle.quant_cache.supports_a5_mxfp_composite
        and resolve_mla_quant_profile(ctx, layer).is_mxfp8
        and draft.kv_dtype == DTypeCode.FP8_E4M3 and ctx.kv_dtype == DTypeCode.FP8_E4M3
    )


def _context_linear(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, draft: DraftSpec, value: TensorValue,
    width: int, capture: Slot[PhysicalCaptureDeclaration], name: str, *,
    dependencies: tuple[NodeId, ...] = (), materialized: bool = False,
) -> TensorValue:
    """Both block-context projections consume the same checkpoint format as the query."""
    b = em.builder
    mx = bool(draft.layer_plans) and shared_mx_block(ctx, draft, draft.layer_plans[0])
    x = value
    if mx:
        x = b.dynamic_mx_quant(value, name=f"{name}_mx_quant").payload
        for dep in dependencies:
            b.add_control_dep(x, dep)
        em.flush(customize=lambda n: replace(specialize_quant_act_node(n), capture=capture), stamp_rows=False)
    y = b.matmul(
        x, weight_shape=(width, value.layout.shape[-1]), transpose_b=True, name=name, capture=capture,
        control_deps=() if mx else dependencies,
        weight_dtype=Slot.of(x.dtype) if mx else EMPTY_SLOT,
        compute_dtype=Slot.of(x.dtype) if mx else EMPTY_SLOT,
        output_dtype=Slot.of(value.dtype) if mx else EMPTY_SLOT,
    )

    def specialize(n: SsaOpSpec) -> SsaOpSpec:
        if mx:
            n = specialize_quant_gemm_node(n, resolve_mla_quant_profile(ctx, draft.layer_plans[0]), activation=x)
        if materialized:
            n = replace(n, execution=replace(n.execution, lowering=replace(
                n.execution.lowering, context_projection_mode=Slot.of("draft_shared"),
            )))
        return n

    em.flush(customize=specialize, stamp_rows=False)
    return y


def _emit_shared_compressed_context(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    hidden: TensorValue, lengths: tuple[int, ...], versions: list[int],
    capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[NodeId, ...]:
    """Project all context keys once, then publish each normalized, rotated window row."""
    b = em.builder
    rows, hidden_width = hidden.layout.shape
    width = draft.kv_lora_rank or draft.kv_width
    projected = _context_linear(
        em, ctx, draft, hidden, len(draft.layer_plans) * width, capture, "context_wkv_proj",
    )
    ready: tuple[NodeId, ...] = ()
    for idx, layer in enumerate(draft.layer_plans):
        if layer.kv_lora_rank and layer.kv_lora_rank != width:
            raise ModelingError(f"draft_context_kv_width_mismatch:{idx}:{layer.kv_lora_rank}:{width}")
        cap = build_draft_capture_declaration(ctx.step, rows, idx, draft_enforce_eager=plan.draft_enforce_eager)
        kv = b.norm(
            b.narrow(projected, axis=1, start=idx * width, length=width), kind="rmsnorm",
            eps=Slot.of(ctx.model.norm_eps), has_weight=True, name=f"l{idx}.context_kv_norm", capture=cap,
        ).normed
        if layer.mla_do_rope:
            coeff = rotary_sincos_four_layer_geometry(
                tokens=rows, rope_dim=layer.qk_rope_head_dim, dtype=hidden.dtype,
                max_positions=Slot.of(plan.draft_max_model_len or ctx.scenario.capacity.max_model_len),
                pool_id=Slot.of(BufferName(f"draft.l{idx}.rope_sincos_pool")),
            )
            rotated, = b.rotary(
                b.reshape(kv, (rows, 1, width)), rope_dim=layer.qk_rope_head_dim, name=f"l{idx}.context_rope",
                port_geometries=tuple(PortFourLayerGeometry(PortName(p), "input", coeff) for p in ("cos", "sin")),
            )
            b.configure_node(rotated, SsaNodeContractSpec(capture=cap))
            kv = b.reshape(rotated, (rows, width))
        em.flush(stamp_rows=False, native_layer=Slot.of(idx))
        version = versions[idx]
        window = layer.uses_window_compressed_cache or layer.uses_latent_mqa
        alias = advance_mla_cache(b, ctx.stage, idx, version, window=window)
        # Only the last store gates the query block. Chain stores so it covers every bank.
        stored, _ = emit_draft_mla_kv_store(
            em, ctx, kv, (), kv_alias=alias, cap_decl=cap, q_lens=lengths, draft_tokens=rows,
            kv_lora=width, kv_w=width, draft_dtype=hidden.dtype, kv_dt=resolve_dtype_code(draft.kv_dtype, ctx.kv_dtype),
            is_win_cmp=window, is_nope=layer.mla_use_nope,
            supports_a5_dyn=ctx.scenario.stack_policy_bundle.speculation.draft_supports_a5_dynamic_scales,
            name=f"l{idx}.context_kv_store", control_deps=ready,
        )
        versions[idx] = alias.output_state.version
        ready = (NodeId(stored.producer),)
    return ready


def emit_context_bank(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    *, call_id: str, draft_dtype: DTypeCode, prev_dep: NodeId, lengths: tuple[int, ...],
    versions: list[int],
) -> tuple[NodeId, ...]:
    """Return all independent context writers that must precede the query block."""
    feat_rows = sum(lengths)
    b = em.builder
    d_hidden, target_hidden = draft.hidden_size or ctx.model.hidden_size, draft.target_hidden_size or ctx.model.hidden_size
    eps = Slot.of(ctx.model.norm_eps)
    in_width = draft.input_width or (max(1, len(draft.target_layer_ids)) * target_hidden)
    feat_cap = build_draft_capture_declaration(ctx.step, feat_rows, -1, draft_enforce_eager=plan.draft_enforce_eager)
    materialized = materialized_draft_features(ctx, b, feat_cap)
    if materialized.present:
        features = materialized.value
        if features.layout.shape != (feat_rows, in_width) or features.dtype != draft_dtype:
            raise ModelingError(f"draft_aux_projection_mismatch:{features.layout.shape}:{feat_rows}:{in_width}")
        em.flush(customize=lambda n: bind_auxiliary_caller(n, ctx, sequence_parallel=False), stamp_rows=False)
    else:
        features = b.input(f"{call_id}_target_features", (feat_rows, in_width), draft_dtype)
    projected = _context_linear(
        em, ctx, draft, features, d_hidden, feat_cap, "context_features",
        dependencies=(prev_dep,), materialized=materialized.present,
    )
    main_norm = b.norm(projected, kind="rmsnorm", capture=feat_cap, eps=eps, has_weight=True, name="main_norm").normed
    em.flush(stamp_rows=False)
    if draft.uses_shared_compressed_context_kv:
        return _emit_shared_compressed_context(em, ctx, draft, plan, main_norm, lengths, versions, feat_cap)
    if draft.uses_mla_context_prolog:
        ready: list[NodeId] = []
        for idx, layer in enumerate(draft.layer_plans):
            writer = draft_mla_writer(ctx, layer, draft, draft_dtype)
            ver = versions[idx]
            alias = advance_mla_cache(b, ctx.stage, idx, ver, window=False)
            layer_cap = build_draft_capture_declaration(ctx.step, feat_rows, idx, draft_enforce_eager=plan.draft_enforce_eager)
            _, _, stored, _ = emit_draft_mla_prolog_native(
                em, ctx, main_norm, writer, cap_decl=layer_cap, d_layer_idx=idx,
                q_lens=lengths, kv_alias=alias, prefix=f"context_kv{idx}.",
            )
            ready.append(NodeId(stored.producer))
            versions[idx] = alias.output_state.version
        return tuple(ready)
    if draft.uses_fused_context_kv:
        return _emit_fused_context_kv(em, ctx, draft, plan, main_norm, lengths, versions, feat_cap)
    return (NodeId(main_norm.producer),)


def _finalize_draft_mla_prolog(
    node: SsaOpSpec, *, prolog_spec: AttentionKernelSpec, prolog_aliases: tuple[StateAliasSpec, ...],
    prolog_geoms: tuple[PortFourLayerGeometry, ...], kv_dtype: DTypeCode,
) -> SsaOpSpec:
    sym = SymbolName(cann_symbols.MlaPrologV3WeightNz)
    p = prolog_spec.prolog.value
    new_attn = OpAttentionContract(
        attention_contract=Slot.of(NativeAttentionContract(abi=sym, geometry=prolog_spec)),
        kv_layout=Slot.of("PA_BBND"), query_rows=Slot.of(prolog_spec.query_tokens),
        heads=Slot.of(prolog_spec.num_q_heads), head_dim=Slot.of(prolog_spec.head_dim),
        v_head_dim=Slot.of(prolog_spec.v_head_dim), kv_lora_rank=Slot.of(p.kv_lora_rank),
        rotary_dim=Slot.of(p.qk_rope_head_dim), cache_kind=Slot.of("mla"), direct_cache_write=Slot.of(True),
    )
    new_low = OpLoweringContract(native_kind=Slot.of(sym), native_kinds=(sym,))
    new_quant = OpQuantContract(
        input_dtype=Slot.of(DTypeCode.BF16), weight_dtype=Slot.of(DTypeCode.BF16),
        compute_dtype=Slot.of(DTypeCode.BF16), query_dtype=Slot.of(DTypeCode.BF16),
        kv_cache_dtype=Slot.of(kv_dtype), output_dtype=Slot.of(DTypeCode.BF16),
        norm_parameter_dtype=Slot.of(DTypeCode.BF16),
    )
    return replace(
        node,
        quant_role="attention",
        quant=new_quant,
        state_aliases=prolog_aliases,
        port_geometries=prolog_geoms,
        logical_attrs=replace(
            node.logical_attrs,
            native_kind=Slot.of(sym),
            qk_rope_head_dim=Slot.of(p.qk_rope_head_dim),
        ),
        execution=replace(node.execution, attention=new_attn, lowering=new_low),
    )


def _draft_mla_store_contract(
    source: TensorValue, *, plane: StateObligationPlane, kv_lora: int, tokens: int,
    draft_dtype: DTypeCode, kv_dtype: DTypeCode, is_win_cmp: bool, is_nope: bool, supports_a5_dyn: bool,
) -> SsaNodeContractSpec:
    attrs = LogicalOpAttributes(state_obligation_planes=(plane,))
    if not (is_win_cmp or is_nope):
        return SsaNodeContractSpec(logical_attrs=Slot.of(attrs))
    is_c8 = kv_dtype == DTypeCode.INT8 and not is_win_cmp
    use_a5_bf16 = supports_a5_dyn and not is_c8
    abi_s = cann_symbols.ScatterNdUpdate if use_a5_bf16 else "_C_ascend.npu_scatter_nd_update_sk"
    kern_s = "ScatterNdUpdate" if use_a5_bf16 else "ScatterNdUpdateSk"
    row_w = (kv_lora + max(1, ceil(kv_lora / 128)) * 4) if is_c8 else kv_lora
    dt = DTypeCode.INT8 if is_c8 else draft_dtype
    idx_dt = DTypeCode.INT64 if (use_a5_bf16 or is_c8) else DTypeCode.INT32
    coord_cols = 2 if is_win_cmp else 1
    cache_g = TensorGeometry(PortName("var"), Slot.of(dt), Slot.of((tokens, row_w)))
    idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((tokens, coord_cols)))
    upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(source.producer)))
    nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
    sym = Slot.of(SymbolName(kern_s))
    return SsaNodeContractSpec(
        logical_attrs=Slot.of(attrs),
        ports=Slot.of(OpPortContract(tensor_inputs=nc.inputs, tensor_outputs=nc.outputs)),
        lowering=Slot.of(OpLoweringContract(native_kind=sym, kernel=sym, native_implementation=Slot.of(nc))),
    )


def draft_buffer_view(
    em: DraftPassEmitter, port: str, shape: tuple[int, ...], dtype: DTypeCode,
    components: tuple[tuple[PortName, TensorValue], ...] = (), *,
    writes: tuple[NodeId, ...] = (), pool: Slot[NodeId] = EMPTY_SLOT, name: str = "",
) -> TensorValue:
    """Expose a destination of split stores or a scheduler-owned address vector.

    A view has a typed SSA value and no independent native output. A
    second output declaration would erase its dense/address distinction.
    """
    output = PortName(port)
    data, = em.builder.native_vector(
        components, family=OpFamilyId("view"), name=name or f"flash_{port}", extra_deps=writes,
        native_call=Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(output, Slot.of(dtype), Slot.of(shape)),))),
    )
    em.flush(customize=lambda node: replace(
        node, ports=replace(node.ports, primary_output=Slot.of(output), tensor_outputs=(), materialization=Slot.of("view"),
                            materialized=Slot.of(True), source_input=Slot.of(output), alias_of=pool),
        quant=replace(node.quant, quantization_scope=Slot.of("dense" if components or pool.present else "none")),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, launch_count=Slot.of(0))),
    ), stamp_rows=False)
    return data


@dataclass(frozen=True, slots=True)
class DraftMlaWriter:
    """Projection width, logical query heads and actual cache writer for one layer."""

    heads: int
    q_lora: int
    kv_lora: int
    nope: int
    rope: int
    value: int
    flash: bool

    @property
    def projection_heads(self) -> int:
        return 1 << (self.heads - 1).bit_length()


def draft_mla_writer(
    ctx: ReplicaBuildContext, layer: LayerPlan, draft: DraftSpec, dtype: DTypeCode,
) -> DraftMlaWriter:
    """Mirror the PROLOG_V3 strided writer and the FlashMLA head guard in mla_v1."""
    policy = ctx.scenario.stack_policy_bundle.speculation
    par = ctx.scenario.parallel
    width = draft.hidden_size or ctx.model.hidden_size
    heads, rem = divmod(layer.num_heads, par.tp)
    kv_dt = (
        resolve_dtype_code(draft_quant(ctx.model, draft).kv_dtype, ctx.act_dtype)
        if draft.independent_context
        else resolve_dtype_code(draft.kv_dtype, ctx.kv_dtype)
    )
    if (
        not policy.supports_dflash_dspark or not layer.uses_mla
        or layer.uses_window_compressed_cache or layer.mla_use_nope or layer.indexer
        or dtype != DTypeCode.BF16 or kv_dt != DTypeCode.BF16
        or rem or not heads or layer.q_lora_rank not in {1536, 2048}
        or layer.kv_lora_rank != 512 or layer.qk_rope_head_dim != 64
        or layer.qk_nope_head_dim not in {128, 192}
        or width not in {1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192}
    ):
        raise ModelingError(f"unsupported_draft_mla_prolog_geometry:{layer.index}:{width}:{layer.num_heads}:{par.tp}")
    gathered_heads = heads * max(1, par.dcp // par.pcp)
    flash = (
        par.pcp == 1 and layer.num_kv_heads == 1
        and heads in policy.draft_flash_mla_heads and gathered_heads in policy.draft_flash_mla_heads
        and (not layer.window or (draft.kind == DraftKind.DFLASH and par.dcp == 1))
    )
    return DraftMlaWriter(
        heads, layer.q_lora_rank, layer.kv_lora_rank, layer.qk_nope_head_dim,
        layer.qk_rope_head_dim, layer.v_head_dim or layer.qk_nope_head_dim, flash,
    )


def draft_mla_pool_blocks(ctx: ReplicaBuildContext) -> int:
    """View manager pages as kernel pages without changing the resident bytes."""
    count, tail = divmod(ctx.kv_pool_num_blocks * ctx.block_size, ctx.kernel_block_size)
    if tail:
        raise ModelingError(f"draft_mla_pool_not_kernel_aligned:{ctx.block_size}:{ctx.kernel_block_size}")
    return count


def emit_draft_mla_prolog_native(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, normed: TensorValue, writer: DraftMlaWriter,
    *, cap_decl: Slot[PhysicalCaptureDeclaration], d_layer_idx: int, q_lens: tuple[int, ...],
    kv_alias: StateAliasSpec, prefix: str = "",
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    """PROLOG writes NoPE and RoPE cache references, separately from both Q outputs."""
    b = em.builder
    width = normed.layout.shape[-1]
    tokens = sum(q_lens)
    heads, kv_lora, rope = writer.projection_heads, writer.kv_lora, writer.rope
    dtype = normed.dtype
    prefix_pool = f"draft.l{d_layer_idx}"
    # The paged staging bank starts each sequence on a fresh kernel page.
    blocks = (
        sum(ceil(length / ctx.kernel_block_size) for length in q_lens)
        if writer.flash else draft_mla_pool_blocks(ctx)
    )
    # The operator has query_norm_flag=False. Its two cache references expose
    # only the written rows to the next consumer, never the full history.
    out_call = NativeCallDeclaration(
        outputs=tuple(
            TensorGeometry(PortName(port), Slot.of(dtype), Slot.of((tokens, count, dim)))
            for port, count, dim in (
                ("query_out", heads, kv_lora), ("query_rope_out", heads, rope),
                ("kv_cache_ref", 1, kv_lora), ("kr_cache_ref", 1, rope),
            )
        ),
        native_kinds=(cann_symbols.MlaPrologV3WeightNz,),
    )
    q, q_rope, latent, kr = b.native_vector(
        inputs=((PortName("token_x"), normed),), family=OpFamilyId("mla_prolog"),
        native_call=Slot.of(out_call), name=f"{prefix}mla_prolog_v3", capture=cap_decl,
    )
    geoms = build_mla_prolog_port_geometries(
        prefix=f"{prefix_pool}.writer" if writer.flash else prefix_pool,
        tokens=tokens, q_lens=q_lens, local_q_heads=heads, kv_lora=kv_lora, rope_dim=rope,
        num_blocks=blocks, block_size=ctx.kernel_block_size, max_model_len=ctx.scenario.capacity.max_model_len,
        act_dtype=dtype, kv_dtype=dtype, prolog_mode=MlaPrologMode.PROLOG_V3, do_rope=True,
    )
    prolog_spec = AttentionKernelSpec(
        variant="mla_prolog", phase="decode", batch_size=len(q_lens), query_tokens=tokens,
        num_q_heads=heads, num_kv_heads=1, head_dim=kv_lora + rope, v_head_dim=kv_lora,
        sequences=tuple((n, n) for n in q_lens), causal=False, kv_layout="PA_BSND",
        kv_dtype=dtype, query_dtype=dtype, output_dtype=dtype, fa_quant_mode="none",
        mla=Slot.of(MlaParams(kv_lora, writer.q_lora, writer.nope, rope, writer.value, absorbed=True)),
        prolog=Slot.of(MlaPrologParams(
            hidden_size=width, q_lora_rank=writer.q_lora, kv_lora_rank=kv_lora,
            qk_nope_head_dim=writer.nope, qk_rope_head_dim=rope,
            weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0,
            cache_mode="paged", do_rope=True, batch_seq_fused=False, emit_query_norm_out=False,
        )),
        paged=Slot.of(PagedAttentionParams(page_size=ctx.kernel_block_size)),
    )
    em.flush(customize=lambda n: _finalize_draft_mla_prolog(
        n, prolog_spec=prolog_spec, prolog_aliases=() if writer.flash else (kv_alias,),
        prolog_geoms=geoms, kv_dtype=dtype,
    ), native_layer=Slot.of(d_layer_idx))
    if not writer.flash:
        return q, q_rope, latent, kr

    # _prolog_v3_writer_workspace stages the active rows only. The scatter
    # consumes the original slots and is the sole writer to rank-owned KV.
    writes = tuple(
        PortFourLayerGeometry(PortName(port), "inout", paged_kv_four_layer_geometry(
            seq_lens=q_lens, num_blocks=draft_mla_pool_blocks(ctx), block_size=ctx.kernel_block_size,
            kv_heads=1, head_dim=dim, dtype=dtype, access_mode="write",
            pool_id=Slot.of(BufferName(f"{prefix_pool}.{pool}")),
        )) for port, pool, dim in (("kv_cache_k", "mla_kv_pool", kv_lora), ("kv_cache_v", "mla_kr_pool", rope))
    )
    stored, stored_kr = b.cache_store_multi(
        latent, kind="cache_store", cache_kind=Slot.of("mla"), kv_plane_count=Slot.of(2),
        kv_layout="ND", extra_inputs=((PortName("value"), kr),),
        extra_outputs=(TensorGeometry(PortName("kr_cache"), Slot.of(dtype), Slot.of(kr.layout.shape)),),
        row_bytes=Slot.of((kv_lora + rope) * 2), port_geometries=writes, state_aliases=(kv_alias,),
        name=f"{prefix}kv_scatter",
    )
    b.configure_node(stored, SsaNodeContractSpec(
        ports=Slot.of(OpPortContract(kv_ports=(
            KvPortGeometry(PortName("key"), 1, kv_lora, dtype),
            KvPortGeometry(PortName("value"), 1, rope, dtype),
        ))),
    ))
    em.flush(customize=lambda n: replace(n, capture=cap_decl), native_layer=Slot.of(d_layer_idx))
    return q, q_rope, stored, stored_kr


def _emit_draft_mla_c8_pack_concat(
    em: DraftPassEmitter, kv_c: TensorValue, *, draft_dtype: DTypeCode,
    draft_tokens: int, kv_lora: int, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, int]:
    """Emit dynamic block-quant and packed int8+fp32-scale concatenation for NoPE C8 draft KV cache."""
    b = em.builder
    scale_cols = max(1, ceil(kv_lora / 128))
    packed_row_bytes = kv_lora + scale_cols * 4
    bq_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",),
        inputs=(TensorGeometry(PortName("x"), Slot.of(draft_dtype), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(kv_c.producer))),),
        outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((draft_tokens, scale_cols)))),
    )
    q_val, q_sc = b.native_vector(((PortName("x"), kv_c),), family=OpFamilyId("quantize"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(bq_call), name="kv_c8_block_quant", capture=cap_decl)
    em.flush(customize=lambda n: replace(
        n,
        ports=replace(n.ports, tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(draft_dtype), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(n.data_deps[0]))),), tensor_outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((draft_tokens, scale_cols))))),
        quant=replace(n.quant, input_dtype=Slot.of(draft_dtype), output_dtype=Slot.of(DTypeCode.INT8), group_size=Slot.of(128), activation_group_size=Slot.of(128), scale_dtype=Slot.of(DTypeCode.FP32)),
        logical_attrs=replace(n.logical_attrs, native_kind=Slot.of(SymbolName("DynamicBlockQuant"))),
        execution=replace(n.execution, lowering=replace(n.execution.lowering, native_kind=Slot.of(SymbolName("DynamicBlockQuant")), native_implementation=Slot.of(NativeCallDeclaration(abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",), inputs=(TensorGeometry(PortName("x"), Slot.of(draft_dtype), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(n.data_deps[0]))),), outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((draft_tokens, scale_cols)))))), semantic_family=Slot.of(OpFamilyId("quantize")))),
    ))
    cat_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",),
        inputs=(
            TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(q_val.producer)), producer_port=Slot.of(PortName("y"))),
            TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes - kv_lora)), producer=Slot.of(NodeId(q_sc.producer)), producer_port=Slot.of(PortName("scale"))),
        ),
        outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes))),),
    )
    packed_out = b.native_vector(((PortName("x"), q_val),), family=OpFamilyId("tensor_materialization"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(cat_call), name="kv_c8_pack_concat", capture=cap_decl)[0]
    em.flush(customize=lambda n: replace(
        n,
        logical_attrs=replace(n.logical_attrs, native_kind=Slot.of(SymbolName("ConcatD"))),
        ports=replace(n.ports, tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(n.data_deps[0])), producer_port=Slot.of(PortName("y"))), TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes - kv_lora)), producer=Slot.of(NodeId(n.data_deps[0])), producer_port=Slot.of(PortName("scale")))), tensor_outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes))),)),
        execution=replace(n.execution, lowering=replace(n.execution.lowering, native_kind=Slot.of(SymbolName("ConcatD")), native_implementation=Slot.of(NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",), inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(n.data_deps[0])), producer_port=Slot.of(PortName("y"))), TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes - kv_lora)), producer=Slot.of(NodeId(n.data_deps[0])), producer_port=Slot.of(PortName("scale")))), outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes))),))), semantic_family=Slot.of(OpFamilyId("tensor_materialization")))),
    ))
    return packed_out, packed_row_bytes


def emit_draft_mla_kv_store(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, kv_c: TensorValue, kv_extra: tuple[tuple[PortName, TensorValue], ...],
    *, kv_alias: StateAliasSpec, cap_decl: Slot[PhysicalCaptureDeclaration], q_lens: tuple[int, ...],
    draft_tokens: int, kv_lora: int, kv_w: int, draft_dtype: DTypeCode, kv_dt: DTypeCode,
    is_win_cmp: bool, is_nope: bool, supports_a5_dyn: bool,
    name: str = "kv_cache_store", control_deps: tuple[NodeId, ...] = (),
) -> tuple[TensorValue, TensorValue | None]:
    """Emit draft MLA KV cache store plus optional C8 k/v views."""
    b = em.builder
    store_port = PortName("ori_kv") if is_win_cmp else PortName("kv_cache")
    kv_plane = kv_alias.input_state.plane
    kv_w_geom = paged_kv_four_layer_geometry(
        seq_lens=q_lens, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=1,
        head_dim=kv_w, dtype=kv_dt, access_mode="write", pool_id=kv_alias.backing_pool_id,
    )
    store_cache_kind: CacheKind = "swa" if is_win_cmp else "mla"
    store_in = kv_c
    row_bytes: Slot[int] = EMPTY_SLOT
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    if is_nope and kv_dt == DTypeCode.INT8 and not is_win_cmp:
        store_in, packed_row_bytes = _emit_draft_mla_c8_pack_concat(
            em, kv_c, draft_dtype=draft_dtype, draft_tokens=draft_tokens, kv_lora=kv_lora, cap_decl=cap_decl,
        )
        row_bytes, output_dtype = Slot.of(packed_row_bytes), Slot.of(DTypeCode.INT8)
    if is_win_cmp and kv_dt == DTypeCode.FP8_E4M3 and supports_a5_dyn:
        rep = CacheRepresentation(
            region="window", dtype=kv_dt, group_size=Slot.of(_MQSMLA_WINDOW_GROUP),
            packed_elements=Slot.of(1), scale_dtype=Slot.of(DTypeCode.BF16),
        )
        kv_stored = b.cache_store(
            store_in, kind="cache_store", cache_format=Slot.of(rep), cache_kind=Slot.of(store_cache_kind),
            kv_plane_count=Slot.of(1), kv_layout="PA_BBND", output_dtype=Slot.of(kv_dt),
            port_geometries=(PortFourLayerGeometry(store_port, "inout", kv_w_geom),),
            state_aliases=(kv_alias,), name=name, capture=cap_decl, control_deps=control_deps,
        )
        em.flush(customize=lambda n: _specialize_mqsmla_store_node(
            n, store_dtype=kv_dt, rows=draft_tokens, kv_lora=kv_lora, act_dtype=draft_dtype, is_a5=True,
        ), native_layer=kv_alias.input_state.native_layer_id)
        return kv_stored, None
    kv_stored = b.cache_store(
        store_in, kind="cache_store", cache_kind=Slot.of(store_cache_kind), kv_plane_count=Slot.of(1),
        kv_layout="PA_BBND", extra_inputs=kv_extra, row_bytes=row_bytes, output_dtype=output_dtype,
        port_geometries=(PortFourLayerGeometry(store_port, "inout", kv_w_geom),),
        state_aliases=(kv_alias,), name=name, capture=cap_decl, control_deps=control_deps,
    )
    b.configure_node(kv_stored, _draft_mla_store_contract(
        store_in, plane=kv_plane, kv_lora=kv_lora, tokens=draft_tokens,
        draft_dtype=draft_dtype, kv_dtype=kv_dt, is_win_cmp=is_win_cmp, is_nope=is_nope,
        supports_a5_dyn=supports_a5_dyn,
    ))
    em.flush(native_layer=kv_alias.input_state.native_layer_id)
    if kv_dt == DTypeCode.INT8 and not is_win_cmp and not is_nope:
        kv_out_lay = Slot.of(TensorLayout.contiguous((draft_tokens, 1, kv_lora)))
        kv_k_view = b.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_k_view")[0]
        kv_v_view = b.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_v_view")[0]
        em.flush()
        return kv_k_view, kv_v_view
    return kv_stored, None


MX_GROUP_SIZE = 32
MX_SCALE_PACK = 2


def draft_mx_kv_inputs(
    em: DraftPassEmitter, key: TensorValue, value: TensorValue,
    capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Prepare the PA_NZ inputs of attention_c8_mxfp.py:899–917.

    K has dynamic per-32 scales. V uses the checkpoint reciprocal for
    each channel, shared across all rows. Initializing E8M0 pages and
    restoring recycled pages belong to the allocator (C8KVBlockZeroer),
    outside this layer's forward pass.
    """
    b = em.builder
    key_pair = b.dynamic_mx_quant(
        key, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP8_E8M0,
        group=MX_GROUP_SIZE, pack=MX_SCALE_PACK, name="k_mxfp8_quant", accepts_strided=True,
    )
    em.flush(customize=lambda n: replace(n, capture=capture))
    _, heads, dim = value.layout.shape
    reciprocal = b.input("v_cache_scale_reciprocal", (heads, dim), value.dtype)
    # The A5 ABI table lacks AscendQuantV3. The target GQA Mul/Cast
    # decomposition materializes one extra intermediate. Broadcast the
    # reciprocal across tokens only, as in npu_quantize(axis=-1).
    mul = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",),
        inputs=(
            TensorGeometry(PortName("x1"), Slot.of(value.dtype), Slot.of(value.layout.shape)),
            TensorGeometry(PortName("x2"), Slot.of(value.dtype), Slot.of(reciprocal.layout.shape)),
        ),
        outputs=(TensorGeometry(PortName("y"), Slot.of(value.dtype), Slot.of(value.layout.shape)),),
    )
    (scaled,) = b.native_vector(
        ((PortName("x1"), value), (PortName("x2"), reciprocal)), family=make_op_family("mul"),
        output_dtype=Slot.of(value.dtype), native_call=Slot.of(mul),
        name="v_mxfp8_inv_scale", accepts_strided=True, capture=capture,
    )
    (quantized,) = b.native_vector(
        ((PortName("x"), scaled),), family=make_op_family("cast"),
        output_dtype=Slot.of(DTypeCode.FP8_E4M3), name="v_mxfp8_quant",
        accepts_strided=True, capture=capture,
    )
    em.flush()
    return key_pair.payload, quantized, key_pair.scale


def draft_mx_key_scale_scatter(
    em: DraftPassEmitter, scale: TensorValue, *, page_size: int,
    capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Scatter only addressed K exponent bytes.

    ops/triton/mxfp_k_scale.py loads three int64 index planes (page,
    segment and token fragment). The slot decomposition is step metadata,
    shared by all layers. The scatter reads each of its indices once.
    """
    shape = scale.layout.shape
    rows, byte = shape[0], DTypeCode.UINT8
    slot_dtype = DTypeCode.INT64
    indices = em.builder.input("k_scale_slots", (rows, 3), slot_dtype)
    var = TensorGeometry(PortName("var"), Slot.of(byte), Slot.of(shape))
    call = NativeCallDeclaration(
        abi_id=Slot.of("_C_ascend.npu_scatter_nd_update_sk"),
        native_kinds=("ScatterNdUpdateSk",), kv_rows=Slot.of(rows), block_size=Slot.of(page_size),
        inputs=(
            var, TensorGeometry(PortName("indices"), Slot.of(slot_dtype), Slot.of(indices.layout.shape)),
            TensorGeometry(
                PortName("updates"), Slot.of(byte), Slot.of(shape),
                producer=Slot.of(NodeId(scale.producer)), producer_port=Slot.of(PortName(str(scale.output))),
            ),
        ),
        outputs=(var,),
    )
    stored = em.builder.vector_ssa(
        (VectorTermBinding("var", "indexed_move", "scatter", ("updates", "indices"), shape, byte),),
        ((PortName("updates"), scale), (PortName("indices"), indices)),
        output_bindings=((PortName("var"), PortName("var")),), independent_rows=rows,
        family=make_op_family("tensor_copy"), native_call=Slot.of(call), accepts_strided=True,
        name="k_scale_scatter", capture=capture,
    )
    em.flush(customize=lambda n: replace(
        n, ports=replace(n.ports, tensor_inputs=call.inputs, tensor_outputs=call.outputs),
        execution=replace(n.execution, lowering=replace(
            n.execution.lowering, native_kind=Slot.of(SymbolName("ScatterNdUpdateSk")),
            implementation=Slot.of("ScatterNdUpdateSk"),
        )),
    ))
    return stored


def resolve_draft_gqa_kv_quant(ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec) -> tuple[Literal["none", "mxfp8_qfa"], DTypeCode]:
    if draft.independent_context and draft.uses_fused_context_kv:
        declared = draft_quant(ctx.model, draft)
        return "none", resolve_dtype_code(declared.kv_dtype, ctx.act_dtype)
    scen_kv = ctx.scenario.quant.kv_cache_dtype.strip().lower()
    if scen_kv in _MXFP8_QFA_TOKENS:
        return "mxfp8_qfa", DTypeCode.FP8_E4M3
    if not is_set(ctx.scenario.spec.opt.kv_cache_dtype) or scen_kv in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}:
        for qslot in (ctx.model.quant, ctx.scenario.model_spec.quant):
            if not qslot.present:
                continue
            qspec = qslot.value
            kv_tag = next((v for k, v in reversed(qspec.source) if k == QuantSource.KV_CACHE_TAG), "")
            layer_kv = apply_layer_quant_override(qspec, d_plan).kv_dtype.strip().lower()
            if kv_tag == DtypeAlias.MXFP8_E4M3 or layer_kv in _MXFP8_QFA_TOKENS:
                return "mxfp8_qfa", DTypeCode.FP8_E4M3
    return "none", resolve_dtype_code(draft.kv_dtype, ctx.kv_dtype)
