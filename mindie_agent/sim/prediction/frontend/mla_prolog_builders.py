# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit native and decomposed MLA prolog declarations."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypedDict

from mindie_agent.sim.catalog.ops import CUBE_TILE_ALIGN, compute_dtype_for
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_QUANT_CONTRACT
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    NativeSelection,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import (
    HOST_ADAPTER_REPOSITORY,
    HOST_ADAPTER_SOURCE,
    WEIGHT_QUANT_BF16,
    WEIGHT_QUANT_FP8,
    WEIGHT_QUANT_INT8,
    WEIGHT_QUANT_MXFP8,
)
from mindie_agent.sim.prediction.structure_groups import (
    _DeclaredSubgraph,
    _MlaPrologView,
    _PackedCacheDeclaration,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.prediction.ssa_builder import SsaBridgePhase
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec

    class _DeclarePrologLogical(Protocol):
        def __call__(
            self, nodes: Sequence[LogicalOpNode], /, *, prefix: str, plan: LayerPlan,
            model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, tokens: int,
            members: Sequence[str], q_a: str | None, q_b: str | None, kv_a: str | None,
            q_absorb: str | None = ..., **options: JsonValue,
        ) -> tuple[LogicalOpNode, ...]: ...

    class _PrologModule(Protocol):
        @property
        def declare_prolog_logical(self) -> _DeclarePrologLogical: ...

    class _PrologDispatchSelection(Protocol):
        @property
        def module(self) -> _PrologModule: ...
        @property
        def options(self) -> Mapping[str, JsonValue]: ...

    class _PrologOptions(TypedDict, total=False):
        cache_layout: str | None
        cache_group_size: int

    class _PrologSelection(Protocol):
        @property
        def options(self) -> _PrologOptions: ...

    class _PackedCacheView(TypedDict):
        layout: str
        latent_dtype: str
        rope_dtype: str
        scale_dtype: str
        group_size: int
        payload_bytes: int
        rope_bytes: int
        scale_bytes: int
        row_bytes: int
        component_offsets: dict[str, JsonValue]
        cache_mode: str
        kv_cache_quant_mode: int
        ckvkr_repo_mode: int
        quant_scale_repo_mode: int



LEGACY_V3_IMPLEMENTATION = "ascend_mla_prolog_v3"

_MLAPO_SOURCE = SourceRef("vllm-project/vllm-ascend", "f76408ca5744871adfe43a15a31a458d973b45fd", "vllm_ascend/attention/sfa_v1.py", "59ae03ec5debed9714a565ad1439df298f5c40681cfde91c37b737d0f5375e44")


DEFAULT_PROLOG_HIDDEN = 7168


DEFAULT_PROLOG_HEADS = 16


DEFAULT_QK_NOPE_DIM = 128


SOURCE_REF = HOST_ADAPTER_SOURCE


IMPLEMENTATION = LEGACY_V3_IMPLEMENTATION


ABSORBED_CATEGORY = "mla_absorb"


CACHE_GROUP_SIZE = 128


BF16_CACHE_DTYPES = frozenset({"bf16", "fp8_e4m3"})


MLA_PROLOG_QUERY_LORA_RANKS = frozenset({1536, 2048})


MLA_PROLOG_KV_LORA_RANK = 512


MLA_PROLOG_NOPE_HEAD_DIMS = frozenset({128, 192})


MLA_PROLOG_ROPE_HEAD_DIM = 64


ARCH_A2_A3 = frozenset({"A2", "A3"})


SUPPORTED_PROLOG_ARCHS = frozenset({"A2", "A3", "A5"})


MXFP8_FORMAT = "fp8_e4m3"


E8M0_GROUP_SIZE = 32


BF16_QUERY_QUANT_MODE = 0


SOURCE = {
    "repository": HOST_ADAPTER_REPOSITORY,
    "revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "path": SOURCE_REF.relative_path,
    "sha256": "c4ea3f33ba6c71d9a9163dc397c12d92dba67aa26c292ab1ce52605b3c91ad42",
    "symbols": [
        "AscendSFAImpl.process_weights_after_loading",
        "_sfa_preprocess_prolog_v3",
    ],
    "lines": "596-629,960-1069",
    "boundary": "independent_source_declaration; not_capture_binary_identity",
}


def _resolve_arch(*, runtime: Software | None = None, model: ModelSpec | None = None, arch: str | None = None) -> str:
    del model
    if arch:
        return str(arch).strip().upper()
    if runtime is not None and runtime.stack_context.target_arch:
        return runtime.stack_context.target_arch.strip().upper()
    return ""


def prepare_model(model: ModelSpec, runtime: Software, selection: _PrologSelection) -> ModelSpec:
    from mindie_agent.sim.catalog.quant import projection_quant
    options = selection.options
    arch = _resolve_arch(runtime=runtime, model=model)
    is_mlapo = (
        arch == "A3"
        and not options.get("cache_layout")
        and all(
            runtime.tensor_layouts.get(f"static_act_quant.{r}") == "static_per_tensor"
            for r in ("mla.q_a_proj", "mla.kv_a_proj_with_mqa", "mla.q_b_proj")
        )
    )
    for plan in model.layer_plans:
        if plan.attention == "mla":
            validate(plan=plan, parallel=runtime.parallel, model=model,
                     quant=projection_quant(model.quant.value, plan),
                     lowering_passes=runtime.lowering_passes, arch=arch,
                     mlapo=is_mlapo, **options)
    if options.get("cache_layout"):
        from mindie_agent.sim.catalog.cache_format import with_packed_mla_cache
        rope = max((int(plan.qk_rope_head_dim) for plan in model.layer_plans
                    if plan.attention == "mla"), default=0)
        model = with_packed_mla_cache(model, rope)
    # The source asserts an unquantized kv_b checkpoint. The same category
    # governs UK/UV execution and weight capacity, including source bytes.
    exclusions = tuple({category: None for category in (*model.quant.value.exclusions, ABSORBED_CATEGORY)})
    quant = replace(model.quant.value, exclusions=exclusions)
    return replace(model, quant=Slot.of(quant))


DRAFT_SCOPES = frozenset({"draft", "mtp", "dspark", "standalone_draft"})


def _effective_cache_layout(plan: LayerPlan, quant: QuantSpec, cache_layout: str | None) -> str | None:
    """Unpacked draft MLA layers ignore target-forwarded packed C8 cache layout."""
    from mindie_agent.sim.prediction.frontend.packed_prolog import LAYOUT
    if (cache_layout == LAYOUT
            and plan.scope in DRAFT_SCOPES
            and quant.kv_dtype in BF16_CACHE_DTYPES):
        return None
    return cache_layout


def _indexer_q_category(quant: QuantSpec | None) -> str:
    overrides = dict((quant.category_overrides if quant is not None else ()) or ())
    exclusions = set((quant.exclusions if quant is not None else ()) or ())
    if "indexer.wq" in overrides or "indexer.wq" in exclusions:
        return "indexer.wq"
    if "indexer_fp8" in overrides or "indexer_fp8" in exclusions:
        return "indexer_fp8"
    return "indexer.wq"


def _prolog_port_formats(quant: QuantSpec) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    qa_w = quant.format_for("mla.q_a")
    qb_w = quant.format_for("mla.q_b")
    kva_w = quant.format_for("mla.kv_a")
    qa_act = compute_dtype_for(quant, "mla.q_a")[1]
    qb_act = compute_dtype_for(quant, "mla.q_b")[1]
    kva_act = compute_dtype_for(quant, "mla.kv_a")[1]
    return (qa_w, qb_w, kva_w), (qa_act, qb_act, kva_act)


def _resolved_projection_format(quant: QuantSpec) -> tuple[str, str]:
    w_ports, act_ports = _prolog_port_formats(quant)
    if len(set(w_ports)) != 1 or len(set(act_ports)) != 1:
        raise ModelingError("mla_prolog_v3_projection_port_precision_mismatch")
    return w_ports[0], act_ports[0]


def validate(
    *, plan: LayerPlan, parallel: ParallelSpec, model: ModelSpec, quant: QuantSpec,
    lowering_passes: Collection[str], cache_layout: str | None = None,
    cache_group_size: int = CACHE_GROUP_SIZE, arch: str | None = None,
    mlapo: bool = False,
) -> None:
    from mindie_agent.sim.prediction.frontend.packed_prolog import (
        LAYOUT,
        SUPPORTED_QUERY_FORMATS,
        view,
    )
    cache_layout = _effective_cache_layout(plan, quant, cache_layout)
    packed = cache_layout == LAYOUT
    if cache_layout not in (None, LAYOUT):
        raise ModelingError("mla_prolog_v3_cache_layout_dtype_mismatch")
    proj_w, proj_act = _resolved_projection_format(quant)
    arch_norm = _resolve_arch(model=model, arch=arch)
    if arch_norm:
        if arch_norm not in SUPPORTED_PROLOG_ARCHS:
            raise ModelingError(f"mla_prolog_v3_arch_unsupported:{arch_norm}")
        if arch_norm in ARCH_A2_A3:
            if proj_w == MXFP8_FORMAT or proj_act == MXFP8_FORMAT:
                raise ModelingError("mla_prolog_v4_mxfp8_requires_a5")
            if str(quant.kv_dtype or "").strip().lower().startswith("fp8"):
                raise ModelingError("mla_prolog_v3_fp8_kv_requires_a5")
    allowed_packed_kv = {"int8", MXFP8_FORMAT} if proj_w == MXFP8_FORMAT else {"int8"}
    if packed and quant.kv_dtype not in allowed_packed_kv:
        raise ModelingError("mla_prolog_v3_cache_layout_dtype_mismatch")
    if packed:
        # DCP keeps one rank-owned row slice; it does not change the C8 row ABI.
        view(plan.kv_lora_rank, plan.qk_rope_head_dim, cache_group_size,
             query_format=proj_act, cache_dtype=quant.kv_dtype)
        if proj_w not in SUPPORTED_QUERY_FORMATS or proj_act != proj_w:
            raise ModelingError("mla_prolog_packed_requires_declared_projection_operands")
    if (plan.mla_variant != "latent_mla" or plan.cache_kind != "dense"
            or plan.kv_lora_rank != MLA_PROLOG_KV_LORA_RANK
            or plan.qk_nope_head_dim not in MLA_PROLOG_NOPE_HEAD_DIMS
            or plan.qk_rope_head_dim != MLA_PROLOG_ROPE_HEAD_DIM
            or parallel.cp < 1 or parallel.pcp < 1
            or model.activation_dtype != "bf16"
            or (quant.kv_dtype not in BF16_CACHE_DTYPES and not packed)
            or proj_w not in {"bf16", "int8", "fp8_e4m3"}):
        raise ModelingError("mla_prolog_v3_declared_operand_domain_unsupported")
    # The V3/V4 prolog owns one fused Q-A reduction; its source kernel is
    # admitted only for CANN's declared LoRA ranks (1536, 2048).
    if (plan.q_lora_rank
            and plan.q_lora_rank not in MLA_PROLOG_QUERY_LORA_RANKS):
        # A direct-Q plan has no Q-LoRA prolog at all; its own builder raises
        # the direct-Q boundary instead of this rank guard.
        raise ModelingError("mla_prolog_v3_query_lora_rank_unsupported")
    if proj_act != model.activation_dtype:
        if "activation_quantization" not in lowering_passes:
            raise ModelingError("mla_prolog_v3_quantized_operands_require_activation_quantization")
        idx_q_cat = _indexer_q_category(quant)
        if (not mlapo and (plan.indexer or plan.owns_topk or plan.index_query_per_layer)
                and compute_dtype_for(quant, idx_q_cat)[1] != proj_act):
            # The selected source exposes the same quantized normalized query
            # and scales to q_b and index_q. A BF16 indexer needs a different
            # externally visible producer and therefore another source domain.
            raise ModelingError("mla_prolog_v3_query_norm_indexer_activation_mismatch")


def _is_mxfp8_projection(quant: QuantSpec) -> bool:
    """Return True only for true MXFP8 (E4M3 + group-32 E8M0 scales), not FP32-scaled FP8."""
    w_ports, act_ports = _prolog_port_formats(quant)
    if not (all(fmt == MXFP8_FORMAT for fmt in w_ports) and all(fmt == MXFP8_FORMAT for fmt in act_ports)):
        return False
    for category in ("mla.q_a", "mla.q_b", "mla.kv_a"):
        resolved = quant.for_category(category)
        w_scale = str(resolved.scale_format or "").strip().lower()
        act_scale = str(resolved.activation_scale_format or w_scale).strip().lower()
        if w_scale != "fp8_e8m0" or act_scale != "fp8_e8m0":
            return False
        w_block = resolved.weight_block
        w_group = int(w_block[-1]) if w_block else 0
        act_group = int(resolved.activation_group_size or 0)
        if act_group != E8M0_GROUP_SIZE and w_group != E8M0_GROUP_SIZE:
            return False
    return True


def _native_kind(packed: bool, quant: QuantSpec, *, do_rope: bool = True) -> str:
    from mindie_agent.sim.prediction.frontend.packed_prolog import (
        NATIVE_KIND_V3,
        NATIVE_KIND_V4,
    )
    del packed
    if not do_rope:
        return NATIVE_KIND_V4
    if _is_mxfp8_projection(quant):
        return NATIVE_KIND_V4
    return NATIVE_KIND_V3


_NZ_INT8_C0 = 32


def _mlapo_native_call(
    tokens: int, hidden: int, heads: int, q_rank: int, kv_rank: int, nope: int, rope: int,
) -> NativeCallDeclaration:
    """A3 SFA csrc call, in aclnnMlaPreprocess order, with inner_out enabled."""
    bf16, i8, i32, f32 = DTypeCode.BF16, DTypeCode.INT8, DTypeCode.INT32, DTypeCode.FP32
    nz, dqkv_w, uq_w = Slot.of(TensorLayoutDeclaration(format="FRACTAL_NZ")), q_rank + kv_rank + rope, heads * (nope + rope)

    def nz_view(rows: int, cols: int) -> tuple[int, ...]:
        # _process_weights_for_fused_mlapo applies transdata(N,K) and adds
        # a leading singleton. KV+RoPE precede Q within a single weight.
        n_blocks = -(-cols // _NZ_INT8_C0)
        m_cubed = -(-rows // CUBE_TILE_ALIGN) * CUBE_TILE_ALIGN
        return (1, n_blocks, m_cubed, _NZ_INT8_C0)

    ins: tuple[tuple[str, DTypeCode, tuple[int, ...]], ...] = (
        ("input", bf16, (tokens, hidden)), ("quant_scale_0", bf16, (1,)), ("quant_offset_0", i8, (1,)),
        ("wdqkv", i8, nz_view(dqkv_w, hidden)), ("bias_0", i32, (dqkv_w,)),
        ("gamma_1", bf16, (q_rank,)), ("beta_1", bf16, (q_rank,)), ("quant_scale_1", bf16, (1,)),
        ("quant_offset_1", i8, (1,)), ("gamma_2", bf16, (kv_rank,)),
        ("sin", bf16, (tokens, rope)), ("cos", bf16, (tokens, rope)),
        ("sin_2", bf16, (tokens, rope)), ("cos_2", bf16, (tokens, rope)),
        ("kv_cache", bf16, (tokens, 1, kv_rank)), ("slot_mapping", i32, (tokens,)),
        ("wuq", i8, nz_view(uq_w, q_rank)), ("bias_1", i32, (uq_w,)), ("wuk", bf16, (heads, nope, kv_rank)),
        ("descale_0", f32, (dqkv_w,)), ("descale_1", f32, (uq_w,)),
        ("ctkv_scale", bf16, (1,)), ("q_nope_scale", bf16, (1,)),
    )
    outs: tuple[tuple[str, DTypeCode, tuple[int, ...]], ...] = (
        ("q_out", bf16, (tokens, heads, kv_rank)), ("kv_cache_out", bf16, (tokens, 1, kv_rank)),
        ("q_rope_out", bf16, (tokens, heads, rope)), ("kr_cache_out", bf16, (tokens, 1, rope)),
        ("norm", bf16, (tokens, q_rank)),
    )
    return NativeCallDeclaration(
        inputs=tuple(TensorGeometry(PortName(n), Slot.of(dt), Slot.of(sh), layout=nz if n in {"wdqkv", "wuq"} else EMPTY_SLOT) for n, dt, sh in ins),
        outputs=tuple(TensorGeometry(PortName(n), Slot.of(dt), Slot.of(sh)) for n, dt, sh in outs),
        native_kinds=("MlaPreprocess",),
    )


def _attach_prolog_group_logical(
    nodes: Sequence[LogicalOpNode], *, key: str, members: Sequence[str], entries: Sequence[str],
    anchor: str, native_kind: str, source_fields: Mapping[str, JsonValue] | None,
    fusion_status: str, fusion_reason: str, native_fusion_eligible: bool,
    prolog_view: _MlaPrologView,
) -> tuple[LogicalOpNode, ...]:
    selected, entry_set = frozenset(members), frozenset(entries)
    selection = NativeSelection(
        implementation=native_kind,
        selector_label=(fusion_status or "declared") if native_fusion_eligible else "ineligible",
        reason=fusion_reason,
    )
    group_source = (
        Slot.of(DeclarationSource(
            name=key,
            repository=str(source_fields.get("repository") or ""),
            revision=str(source_fields.get("revision") or ""),
            path=str(source_fields.get("relative_path") or ""),
            symbol=str(source_fields.get("symbol") or ""),
            sha256=str(source_fields.get("source_sha256") or ""),
        )) if source_fields else EMPTY_SLOT
    )
    membership = _DeclaredSubgraph(
        key=key, role=Slot.of("mla_prolog"), block=Slot.of("attention"), kind=Slot.of("mla"),
        member_ids=tuple(NodeId(m) for m in members), output_ports=(),
        entry_ids=tuple(NodeId(e) for e in entries), outputs=(),
        selection=Slot.of(selection), source=group_source,
        native_fusion_eligible=native_fusion_eligible,
        mla_prolog=Slot.of(prolog_view),
    )
    updated: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id not in selected:
            updated.append(node)
            continue
        low = node.execution.lowering
        updated.append(replace(
            node,
            execution=replace(node.execution, lowering=replace(
                low,
                structure_block=Slot.of("attention"),
                structure_subgraph_memberships=(*low.structure_subgraph_memberships, membership),
                structure_subgraph_entries=(*low.structure_subgraph_entries, membership)
                if node.op_id in entry_set else low.structure_subgraph_entries,
                structure_subgraphs=(*low.structure_subgraphs, membership)
                if node.op_id == anchor else low.structure_subgraphs,
            )),
        ))
    return tuple(updated)


def declare_prolog_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, tokens: int, members: Sequence[str],
    q_a: str | None, q_b: str | None, kv_a: str | None, q_absorb: str | None = None,
    anchor: str | None = None, cache_layout: str | None = None,
    cache_group_size: int = CACHE_GROUP_SIZE, mlapo: bool = False,
    fused: bool = True, reason: str = "mla_prolog_unfused",
) -> tuple[LogicalOpNode, ...]:
    """Attach fused or semantic ``mla_prolog`` subgraph membership on pure SSA ``LogicalOpNode``s."""
    by_id = {node.op_id: node for node in nodes}
    do_rope = bool(plan.mla_do_rope)
    query_norm_output = bool(plan.indexer or plan.owns_topk or plan.index_query_per_layer)
    if not fused:
        filtered = tuple({op_id: None for op_id in members if op_id in by_id})
        if not filtered:
            return tuple(nodes)
        entries = tuple({op_id: None for op_id in (q_a, kv_a) if op_id in by_id}) or (filtered[0],)
        target_anchor = anchor if anchor is not None and anchor in by_id else filtered[-1]
        qa = by_id[q_a].quant if q_a is not None and q_a in by_id else EMPTY_OP_QUANT_CONTRACT
        qb = by_id[q_b].quant if q_b is not None and q_b in by_id else EMPTY_OP_QUANT_CONTRACT
        kva = by_id[kv_a].quant if kv_a is not None and kv_a in by_id else EMPTY_OP_QUANT_CONTRACT
        absorb = by_id[q_absorb].quant if q_absorb is not None and q_absorb in by_id else EMPTY_OP_QUANT_CONTRACT
        native_kind = _native_kind(False, quant, do_rope=do_rope)
        default_fmt = quant.format_for("mla")
        prolog_view = _MlaPrologView(
            plan.kv_lora_rank, plan.qk_rope_head_dim,
            qa.activation_format.value.value if qa.activation_format.present else model.activation_dtype,
            quant.kv_dtype,
            (qa.weight_format.text_or(default_fmt), qb.weight_format.text_or(default_fmt), kva.weight_format.text_or(default_fmt)),
            absorb.weight_format.value if absorb.weight_format.present else "",
            model.activation_dtype,
            qb.activation_format.value.value if qb.activation_format.present else model.activation_dtype,
            False,
        )
        return _attach_prolog_group_logical(
            nodes, key=prefix + ".mla_prolog_semantic", members=filtered, entries=entries,
            anchor=target_anchor, native_kind=native_kind,
            source_fields={"kind": "semantic_builder", "module": __name__},
            fusion_status="unfused_decomposed", fusion_reason=reason,
            native_fusion_eligible=False, prolog_view=prolog_view,
        )
    if q_a is None or q_b is None or kv_a is None or q_absorb is None:
        raise ModelingError("mla_prolog_fused_members_required")
    from mindie_agent.sim.prediction.frontend.packed_prolog import (
        LAYOUT,
        SOURCE_V4,
        packed_operand_scales,
    )
    from mindie_agent.sim.prediction.frontend.packed_prolog import (
        SOURCE as PACKED_SOURCE,
    )
    from mindie_agent.sim.prediction.frontend.packed_prolog import (
        view as packed_view,
    )
    cache_layout = _effective_cache_layout(plan, quant, cache_layout)
    packed = cache_layout == LAYOUT
    qa, qb, kva, absorb = (by_id[key].quant for key in (q_a, q_b, kv_a, q_absorb))
    proj_w, proj_act = _resolved_projection_format(quant)
    local_heads = plan.num_heads // parallel.tp
    cache: _PackedCacheView | None = None
    packed_decl: Slot[_PackedCacheDeclaration] = EMPTY_SLOT
    if packed:
        packed_cache: _PackedCacheView = packed_view(
            plan.kv_lora_rank, plan.qk_rope_head_dim, cache_group_size,
            query_format=proj_act, cache_dtype=quant.kv_dtype,
        )
        cache = packed_cache
        packed_operand_scales(
            tokens=tokens, hidden=model.hidden_size, local_heads=local_heads,
            q_lora_rank=plan.q_lora_rank, kv_lora_rank=plan.kv_lora_rank,
            qk_nope_head_dim=plan.qk_nope_head_dim, qk_rope_head_dim=plan.qk_rope_head_dim,
            query_format=proj_act,
        )
        packed_decl = Slot.of(_PackedCacheDeclaration(
            cache["layout"], cache["latent_dtype"], cache["rope_dtype"], cache["scale_dtype"],
            cache["group_size"], cache["payload_bytes"], cache["rope_bytes"], cache["scale_bytes"],
            cache["row_bytes"], cache["cache_mode"], cache["kv_cache_quant_mode"],
            cache["ckvkr_repo_mode"], cache["quant_scale_repo_mode"],
        ))
    native_kind = "MlaPreprocess" if mlapo else _native_kind(packed, quant, do_rope=do_rope)
    is_v4 = native_kind.endswith("V4WeightNz")
    mxfp8_query = _is_mxfp8_projection(quant)
    work = list(nodes)
    if mlapo:
        idx = next(i for i, node in enumerate(work) if node.op_id == q_absorb)
        ex = work[idx].execution
        call = _mlapo_native_call(
            tokens, model.hidden_size, local_heads, plan.q_lora_rank,
            plan.kv_lora_rank, plan.qk_nope_head_dim, plan.qk_rope_head_dim,
        )
        work[idx] = replace(
            work[idx],
            execution=replace(
                ex, attention=replace(ex.attention, rotary_dim=Slot.of(plan.qk_rope_head_dim)),
                lowering=replace(ex.lowering, native_call=Slot.of(call)),
            ),
        )
    raw_source = project_json(_MLAPO_SOURCE.to_dict() if mlapo else SOURCE_V4 if is_v4 else PACKED_SOURCE if packed else SOURCE)
    source_fields = raw_source if isinstance(raw_source, Mapping) else None
    attention_call = Slot.of(NativeAttentionContract(
        SymbolName(native_kind),
        AttentionKernelSpec(
            variant="mla_prolog", phase="decode" if by_id[q_a].role == "decode" else "prefill",
            query_tokens=tokens, num_q_heads=local_heads, head_dim=plan.kv_lora_rank,
            v_head_dim=plan.kv_lora_rank, query_dtype=qa.activation_format.value,
            kv_dtype=parse_dtype_code(quant.kv_dtype), output_dtype=parse_dtype_code(model.activation_dtype),
            prolog=Slot.of(MlaPrologParams(
                model.hidden_size, plan.q_lora_rank, plan.kv_lora_rank,
                plan.qk_nope_head_dim, plan.qk_rope_head_dim,
                weight_quant_mode=WEIGHT_QUANT_MXFP8 if mxfp8_query
                else WEIGHT_QUANT_FP8 if proj_w == MXFP8_FORMAT
                else WEIGHT_QUANT_INT8 if proj_w == "int8" else WEIGHT_QUANT_BF16,
                kv_cache_quant_mode=cache["kv_cache_quant_mode"] if cache is not None else 0,
                cache_mode="packed_latent" if packed else "paged",
                do_rope=do_rope, emit_query_norm_out=query_norm_output,
            )),
        ),
    ))
    prolog_view = _MlaPrologView(
        plan.kv_lora_rank, plan.qk_rope_head_dim,
        qa.activation_format.value.value, quant.kv_dtype,
        (str(qa.weight_format.value), str(qb.weight_format.value), str(kva.weight_format.value)),
        str(absorb.weight_format.value), model.activation_dtype,
        qb.activation_format.value.value, packed_decl.present,
        attention_call, packed_decl,
    )
    fusion_reason = (
        "mlapo_selected" if mlapo
        else ("mla_prolog_v4_selected_lowering" if is_v4 else "mla_prolog_v3_selected_lowering")
    )
    return _attach_prolog_group_logical(
        work, key=prefix + ".mla_prolog", members=members, entries=(q_a, kv_a), anchor=q_absorb,
        native_kind=native_kind, source_fields=source_fields,
        fusion_status="fused_framework_enable", fusion_reason=fusion_reason,
        native_fusion_eligible=True, prolog_view=prolog_view,
    )


def declare_semantic_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, tokens: int, members: Sequence[str],
    q_a: str | None, q_b: str | None, kv_a: str | None, q_absorb: str | None = None,
    anchor: str | None = None, reason: str = "mla_prolog_unfused",
) -> tuple[LogicalOpNode, ...]:
    """Declare semantic ``mla_prolog`` subgraph on pure SSA ``LogicalOpNode``s."""
    return declare_prolog_logical(
        nodes, prefix=prefix, plan=plan, model=model, parallel=parallel, quant=quant,
        tokens=tokens, members=members, q_a=q_a, q_b=q_b, kv_a=kv_a, q_absorb=q_absorb,
        anchor=anchor, fused=False, reason=reason,
    )


def _parse_bridge_phase(phase: str) -> SsaBridgePhase:
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode"
            | "vision_encode" | "draft" | "verify" | "denoise_step" | "draft_prefill"
        ):
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_bridge_phase:{phase}")


def cache_store_logical(
    *, prefix: str, common: BuilderCoordinates, quant: QuantSpec,
    deps: Sequence[str], rows: int, plan: LayerPlan,
    cache_layout: str | None = None, cache_group_size: int = CACHE_GROUP_SIZE,
    mlapo: bool = False,
) -> LogicalOpNode | None:
    """Emit packed MLA prolog KV cache store strictly as a pure SSA ``LogicalOpNode``."""
    del cache_group_size, mlapo
    from mindie_agent.sim.prediction.frontend.packed_prolog import LAYOUT, store_logical

    resolved_layout = _effective_cache_layout(plan, quant, cache_layout)
    if resolved_layout != LAYOUT:
        return None
    _, proj_act = _resolved_projection_format(quant)
    return store_logical(
        prefix=prefix, name="kv_store", deps=tuple(deps), rows=rows, plan=plan,
        stage=common["stage"], layer=common["layer"], requests=common["requests"],
        phase=_parse_bridge_phase(common["phase"]),
        query_format=proj_act, cache_dtype=quant.kv_dtype,
    )


def declare_mla_prolog_or_semantic_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, prolog: _PrologDispatchSelection | None, plan: LayerPlan,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, runtime: Software | None,
    arch: str, q: int, q_a: str, q_norm: str, q_b: str, kv_a: str, kv: str, rotary: str,
    produced: str | None, q_ready: str, latent: bool,
    preprocess_mode: str | None = None, unabsorbed_prefill: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Attach fused prolog or semantic unfused prolog metadata onto pure SSA ``LogicalOpNode``s."""
    if prolog:
        declare_fn = prolog.module.declare_prolog_logical
        members = tuple(
            member for member in dict.fromkeys((q_a, q_norm, q_b, kv_a, kv, rotary, produced, q_ready), False)
            if member is not None
        )
        return declare_fn(
            nodes, prefix=prefix, plan=plan, model=model, parallel=parallel, quant=quant,
            tokens=q, members=members, q_a=q_a, q_b=q_b, kv_a=kv_a, q_absorb=q_ready, **prolog.options,
        )
    if not plan.q_lora_rank:
        return tuple(nodes)
    nested_track = (
        runtime.spine_contract.value.stack_track
        if runtime is not None and runtime.spine_contract.present else ""
    )
    track = (
        (runtime.stack_context.stack_track if runtime is not None else "")
        or nested_track
    ).strip().lower()
    if unabsorbed_prefill:
        reason = "unabsorbed_mla_prefill"
    elif track == "eager":
        reason = "eager_unfused_mla_prolog"
    elif preprocess_mode == "mlapo" and arch == "A3":
        reason = "mlapo_selected"
    elif preprocess_mode == "strided_kv_adapter":
        reason = "strided_kv_adapter_selected"
    elif plan.mla_variant != "latent_mla":
        reason = f"mla_variant_{plan.mla_variant}_unfused"
    elif plan.cache_kind != "dense":
        reason = f"cache_kind_{plan.cache_kind}_unfused"
    elif plan.q_lora_rank not in MLA_PROLOG_QUERY_LORA_RANKS:
        reason = f"query_lora_rank_{plan.q_lora_rank}_outside_v3_v4_domain"
    else:
        reason = "mla_prolog_lowering_not_selected"
    return declare_semantic_logical(
        nodes, prefix=prefix, plan=plan, model=model, parallel=parallel, quant=quant,
        tokens=q,
        members=tuple(m for m in (q_a, q_norm, q_b, kv_a, kv, rotary, produced, q_ready) if m is not None),
        q_a=q_a, q_b=q_b, kv_a=kv_a,
        q_absorb=q_ready if (latent and not unabsorbed_prefill) else None,
        anchor=q_ready, reason=reason,
    )
