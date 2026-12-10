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

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypedDict

from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_QUANT_CONTRACT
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
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec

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

_MLAPO_SOURCE = SourceRef(
    "vllm-project/vllm-ascend", "f76408ca5744871adfe43a15a31a458d973b45fd",
    "vllm_ascend/attention/sfa_v1.py", "59ae03ec5debed9714a565ad1439df298f5c40681cfde91c37b737d0f5375e44",
)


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
    if arch:
        return str(arch).strip().upper()
    for carrier in (runtime, model):
        entries = carrier.metadata if carrier is not None else ()
        raw = declared_field(entries, "arch_family").value_or("")
        if raw:
            return str(raw).strip().upper()
    return ""


def prepare_model(model: ModelSpec, runtime: Software, selection: _PrologSelection) -> ModelSpec:
    from mindie_agent.sim.catalog.quant import projection_quant
    options = selection.options
    arch = _resolve_arch(runtime=runtime, model=model)
    for plan in model.layer_plans:
        if plan.attention == "mla":
            validate(plan=plan, parallel=runtime.parallel, model=model,
                     quant=projection_quant(model.quant.value, plan),
                     lowering_passes=runtime.lowering_passes, arch=arch, **options)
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
        if ((plan.indexer or plan.owns_topk or plan.index_query_per_layer)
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


def declare(
    ops: list[OpSpec], *, prefix: str, plan: LayerPlan, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, tokens: int, members: Sequence[str],
    q_a: str, q_b: str, kv_a: str, q_absorb: str, cache_layout: str | None = None,
    cache_group_size: int = CACHE_GROUP_SIZE,
) -> None:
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
    by_id = {op.op_id: op for op in ops}
    qa, qb, kva, absorb = (by_id[key].quant for key in (q_a, q_b, kv_a, q_absorb))
    proj_w, proj_act = _resolved_projection_format(quant)
    local_heads = plan.num_heads // parallel.tp
    cache: _PackedCacheView | None = None
    tok_s_dt = proj_s_dt = ""
    tok_s_sh: Slot[tuple[int, ...]] = EMPTY_SLOT
    proj_s_sh: tuple[tuple[int, int], ...] = ()
    if packed:
        packed_cache: _PackedCacheView = packed_view(plan.kv_lora_rank, plan.qk_rope_head_dim, cache_group_size,
                            query_format=proj_act, cache_dtype=quant.kv_dtype)
        cache = packed_cache
        tok_s_dt, token_scale_shape, proj_s_dt, proj_s_sh = packed_operand_scales(
            tokens=tokens, hidden=model.hidden_size, local_heads=local_heads,
            q_lora_rank=plan.q_lora_rank, kv_lora_rank=plan.kv_lora_rank,
            qk_nope_head_dim=plan.qk_nope_head_dim, qk_rope_head_dim=plan.qk_rope_head_dim,
            query_format=proj_act,
        )
        tok_s_sh = Slot.of(token_scale_shape)
    do_rope = bool(plan.mla_do_rope)
    native_kind = _native_kind(packed, quant, do_rope=do_rope)
    is_v4 = native_kind.endswith("V4WeightNz")
    mxfp8_query = _is_mxfp8_projection(quant)
    query_norm_output = bool(
        plan.indexer or plan.owns_topk or plan.index_query_per_layer)
    # MXFP8 quantizes the normalized query with group-32 E8M0 scales; INT8/BF16
    # keeps one FP32 scale per row (or no scale at all without an index consumer).
    query_norm_scale_dtype = "fp8_e8m0" if mxfp8_query else "fp32"
    query_norm_scale_shape = (
        () if not query_norm_output
        else (tokens, plan.q_lora_rank // E8M0_GROUP_SIZE) if mxfp8_query
        else (tokens, 1))
    source = project_json(SOURCE_V4 if is_v4 else PACKED_SOURCE if packed else SOURCE)
    declare_group(
        ops, key=prefix + ".mla_prolog", role="mla_prolog", family="mla",
        members=members, entries=(q_a, kv_a), anchor=q_absorb,
        view=freeze_json(project_json({
            "tokens": tokens, "hidden": model.hidden_size,
            "heads": local_heads,
            "query_rank": plan.q_lora_rank, "latent_rank": plan.kv_lora_rank,
            "nope_width": plan.qk_nope_head_dim, "rope_width": plan.qk_rope_head_dim,
            "token_dtype": qa.activation_format.value.value,
            "projection_weight_dtypes": (
                qa.weight_format.value, qb.weight_format.value, kva.weight_format.value),
            "absorbed_weight_dtype": absorb.weight_format.value,
            "norm_dtype": model.activation_dtype, "cache_dtype": quant.kv_dtype,
            **({
                "packed_cache": cache,
                "token_scale_dtype": tok_s_dt, "token_scale_shape": tok_s_sh.value_or(()),
                "projection_scale_dtype": proj_s_dt, "projection_scale_shapes": proj_s_sh,
                "query_norm_scale_dtype": query_norm_scale_dtype,
                "query_norm_scale_shape": query_norm_scale_shape,
                "query_nope_scale_shape": (), "rope_cache_output_shape": (),
                } if packed else {}),
            "query_norm_dtype": qb.activation_format.value.value,
            "query_norm_output": query_norm_output,
            "do_rope": do_rope,
            "parallel_cp": int(parallel.cp),
            "query_quant_mode": BF16_QUERY_QUANT_MODE,
        })),
        implementation=freeze_json(project_json({
            "native_kind": native_kind,
            "native_kinds": (
                (native_kind, "MlaPrologV4WeightNz", "MlaPrologV4")
                if is_v4
                else (native_kind, "MlaPrologV3")
            ),
            "selection": IMPLEMENTATION,
            "conditions": {
                "cache_mode": "PA_BSND", "quantized_kv_cache": packed,
                **({"packed_cache": cache} if packed else {}),
                **({"mxfp8_query": True, "e8m0_group": E8M0_GROUP_SIZE}
                   if mxfp8_query else {}),
                "do_rope": do_rope,
                "query_rope_member": do_rope,
                "data_parallel_context": int(parallel.cp),
                "checkpoint_absorbed_weight_dtype": "bf16",
                "query_norm_output": bool(plan.indexer or plan.owns_topk or plan.index_query_per_layer),
                "timing_boundary": "expanded_semantic_operators; no_fused_timing_claim",
            },
        })),
        source=source,
        attention_call=Slot.of(NativeAttentionContract(
            SymbolName(native_kind),
            AttentionKernelSpec(
                variant="mla_prolog", phase="decode" if by_id[q_a].phase == "decode" else "prefill",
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
        )),
        fusion_status="fused_framework_enable",
        fusion_reason=("mla_prolog_v4_selected_lowering"
                       if is_v4 else "mla_prolog_v3_selected_lowering"),
    )


def declare_semantic(
    ops: list[OpSpec], *, prefix: str, plan: LayerPlan, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, tokens: int, members: Sequence[str],
    q_a: str | None, q_b: str | None, kv_a: str | None, q_absorb: str | None = None,
    anchor: str | None = None, reason: str = "mla_prolog_unfused",
) -> None:
    """Declare semantic ``mla_prolog`` subgraph even when V3/V4 fusion is not selected."""
    by_id = {op.op_id: op for op in ops}
    filtered = tuple({op_id: None for op_id in members if op_id in by_id})
    if not filtered:
        return
    entries = tuple({op_id: None for op_id in (q_a, kv_a) if op_id in by_id})
    if not entries:
        entries = (filtered[0],)
    target_anchor = anchor if anchor is not None and anchor in by_id else filtered[-1]
    qa = by_id[q_a].quant if q_a in by_id else EMPTY_OP_QUANT_CONTRACT
    qb = by_id[q_b].quant if q_b in by_id else EMPTY_OP_QUANT_CONTRACT
    kva = by_id[kv_a].quant if kv_a in by_id else EMPTY_OP_QUANT_CONTRACT
    absorb = by_id[q_absorb].quant if q_absorb in by_id else EMPTY_OP_QUANT_CONTRACT
    do_rope = bool(plan.mla_do_rope)
    mlapo_selected = reason == "mlapo_selected"
    native_kinds: tuple[str, ...]
    if mlapo_selected:
        native_kind, native_kinds = "MlaPreprocess", ("MlaPreprocess",)
    else:
        native_kind = _native_kind(False, quant, do_rope=do_rope)
        native_kinds = ((native_kind, "MlaPrologV4WeightNz", "MlaPrologV4")
                        if native_kind.endswith("V4WeightNz") else (native_kind, "MlaPrologV3"))
    query_norm_output = bool(
        plan.indexer or plan.owns_topk or plan.index_query_per_layer)
    default_fmt = quant.format_for("mla")
    declare_group(
        ops, key=prefix + ".mla_prolog_semantic", role="mla_prolog", family="mla",
        members=filtered, entries=entries, anchor=target_anchor,
        view=freeze_json(project_json({
            "tokens": tokens, "hidden": model.hidden_size,
            "heads": max(1, plan.num_heads // max(1, parallel.tp)),
            "query_rank": plan.q_lora_rank, "latent_rank": plan.kv_lora_rank,
            "nope_width": plan.qk_nope_head_dim, "rope_width": plan.qk_rope_head_dim,
            "token_dtype": qa.activation_format.value.value if qa.activation_format.present else model.activation_dtype,
            "projection_weight_dtypes": (
                qa.weight_format.text_or(default_fmt),
                qb.weight_format.text_or(default_fmt),
                kva.weight_format.text_or(default_fmt),
            ),
            "absorbed_weight_dtype": absorb.weight_format.value if absorb.weight_format.present else None,
            "norm_dtype": model.activation_dtype, "cache_dtype": quant.kv_dtype,
            "query_norm_dtype": qb.activation_format.value.value if qb.activation_format.present else model.activation_dtype,
            "query_norm_output": query_norm_output,
            "do_rope": bool(plan.mla_do_rope),
            "parallel_cp": int(parallel.cp),
            "query_quant_mode": BF16_QUERY_QUANT_MODE,
        })),
        implementation=freeze_json(project_json({
            "native_kind": native_kind,
            "native_kinds": native_kinds,
            "selection": None,
            "conditions": {
                "cache_mode": plan.cache_kind,
                "mla_variant": plan.mla_variant,
                "do_rope": bool(plan.mla_do_rope),
                "data_parallel_context": int(parallel.cp),
                "query_norm_output": query_norm_output,
                "timing_boundary": "unfused_semantic_mla_prolog_decomposition",
            },
        })),
        source=project_json(_MLAPO_SOURCE.to_dict()) if mlapo_selected
        else {"kind": "semantic_builder", "module": __name__},
        fusion_status="unfused_decomposed",
        fusion_reason=reason,
        native_fusion_eligible=False,
    )


def cache_store(
    builder: Builder, *, deps: Sequence[str], rows: int, plan: LayerPlan,
    cache_layout: str | None = None, cache_group_size: int = CACHE_GROUP_SIZE,
) -> str | None:
    from mindie_agent.sim.prediction.frontend.packed_prolog import LAYOUT, store
    quant: QuantSpec = builder.quant
    cache_layout = _effective_cache_layout(plan, quant, cache_layout)
    if cache_layout == LAYOUT:
        _, proj_act = _resolved_projection_format(quant)
        stored: str = store(builder, "kv_store", deps, rows, plan,
                            query_format=proj_act, cache_dtype=quant.kv_dtype)
        return stored
    return None
