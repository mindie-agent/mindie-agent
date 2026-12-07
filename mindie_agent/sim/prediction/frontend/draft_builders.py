# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical context-KV graphs for external block drafters."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil
from typing import TYPE_CHECKING, Final, TypedDict

from mindie_agent.sim.catalog.ops import (
    barrier_op,
    cache_store_op,
    compute_dtype_for,
    gemm_op,
    vector_op,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import DTypeFlops, SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, Slot
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import (
    ABI_V3_NZ,
    ABI_V4_NZ,
    DEFAULT_KV_LORA_RANK,
    DEFAULT_QK_ROPE_DIM,
)
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import (
    SCATTER_CACHE_ABI,
)
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.workload import RequestView

    class _OpContext(TypedDict):
        stage: int
        layer: int
        requests: tuple[str, ...]
        phase: str


SOURCE_REF = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/attention/mla_v1.py",
    source_sha256="f7f672e001651a748d2e88ef0f36797ef78db63321ac657f1c7a944c0f561c22",
)


NORM_OPS = 5
ROPE_OPS = 6
PROLOG_RECIPE = "draft_context_mla_prolog_v3"
SCATTER_RECIPE = "draft_context_kv_scatter"
PROLOG_NATIVE_KIND = ABI_V3_NZ
PROLOG_V4_NATIVE_KIND = ABI_V4_NZ
SCATTER_NATIVE_KIND = SCATTER_CACHE_ABI
DYNAMIC_QUANT_RECIPE = "dynamic_quantize"
DYNAMIC_MX_QUANT_OP = "torch_npu.npu_dynamic_mx_quant"
DYNAMIC_INT8_QUANT_OP = "torch_npu.npu_dynamic_quant"
KV_ROW_BYTES_PER_ELEMENT = int(dtype_bytes("bf16"))
SLOT_INDEX_BYTES = 8
ROPE_TRIG_TABLES = 2
MXFP8_QUANT_GROUP_SIZE = 32
MXFP8_SCALE_BYTES = 1
INT8_SCALE_BYTES = int(dtype_bytes("fp32"))
QUANT_VEC_OPS_PER_ELEM = 4
QUANT_VEC_OPS_PER_GROUP = 3
UNIT_CONTEXT_PARALLEL = 1
TWO_CACHE_COMPONENTS = 2

_CONTEXT_SOURCE = SourceRef(
    repository=SOURCE_REF.repository,
    revision="nightly-ci-main-a5-openeuler-cann9.2.1-20261111",
    relative_path="vllm_ascend/models/kimi_k3/kimi_k3_dspark.py",
    source_sha256="",
)


_ASCEND_PROLOG_ARCHS: Final = frozenset({"", "A2", "A3", "A5"})
_FLASHMLA_STAGED_HEADS: Final = frozenset({8, 12, 64, 96})
_FLASHMLA_STAGED_KV_DTYPES: Final = frozenset({"bf16", "bfloat16", "fp16", "float16"})
_CONTIGUOUS_DRAFT_LAYOUTS: Final = frozenset({
    "split_contiguous", "contiguous_components", "contiguous_tuple",
    "component", "two_contiguous", "contiguous",
})
_COMPONENT_MAJOR_DRAFT_LAYOUTS: Final = frozenset({"component_major", "strided_component_major"})
_INTERLEAVED_DRAFT_LAYOUTS: Final = frozenset({"token_fused", "token_interleaved", "combined"})
_STRIDED_DRAFT_LAYOUTS: Final = (
    _COMPONENT_MAJOR_DRAFT_LAYOUTS | _INTERLEAVED_DRAFT_LAYOUTS | {"strided", "paired_sfa"}
)


@dataclass(frozen=True, slots=True)
class _DraftCacheLayout:
    arch: str
    name: str
    contiguous: bool
    allocator: str
    contiguous_components: bool
    interleaved_components: Slot[bool]


def declare_keypool_mtp_cache(model: ModelSpec) -> ModelSpec:
    """Declare the floating MLA cache for the native RoPE-free KeyPool MTP caller."""
    if not model.auxiliary.present or not model.auxiliary.value.mtp.present:
        return model
    auxiliary = model.auxiliary.value
    draft = auxiliary.mtp.value
    if (draft.kind != "mtp" or draft.attention_kind != "mla"
            or draft.independent_context or draft.activation_dtype != "bf16"
            or not draft.weight_category or "kv_dtype" in dict(draft.source)
            or model.quant.value.format_for(draft.weight_category) != "bf16"
            or not draft.layer_plans
            or not all(
                plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
                and plan.index_kpool_compress and not plan.qk_rope_head_dim
                for plan in draft.layer_plans
            )):
        return model
    draft = replace(draft, source=(*draft.source, ("kv_dtype", "bf16")))
    return replace(model, auxiliary=Slot.of(replace(auxiliary, mtp=Slot.of(draft))))


def _has_contiguous_components(fields: JsonObject, *, draft_specific: bool) -> bool:
    legacy_pair = draft_specific and len(fields) == 2 and "mla_kv" not in fields
    paired = legacy_pair or {"mla_nope", "mla_rope"} <= fields.keys() or {"nope", "rope"} <= fields.keys()
    if paired and all(
        not isinstance(item, dict)
        or (value := item.get("contiguous", True)) is JsonNull.NULL
        or bool(value)
        for item in fields.values()
    ):
        return True
    if draft_specific and isinstance(packed := fields.get("mla_kv"), dict):
        contiguous = packed.get("contiguous_components")
        return contiguous is not JsonNull.NULL and bool(contiguous)
    return False


def _resolve_draft_cache_layout(
    model: ModelSpec, runtime: Software | None, machine: Hardware | None,
) -> _DraftCacheLayout:
    model_fields = {key: value for key, value in model.metadata}
    runtime_fields = {key: value for key, value in runtime.metadata} if runtime is not None else {}
    arch = machine.arch_family.strip().upper() if machine is not None else ""
    if not arch and machine is not None and machine.dies:
        arch = machine.dies[0].arch_family.strip().upper()
    if not arch:
        arch_value = runtime_fields.get("arch_family")
        if arch_value is not JsonNull.NULL and arch_value:
            arch = str(arch_value).strip().upper()
    name = next((str(fields["draft_cache_layout"]).strip().lower()
                 for fields in (runtime_fields, model_fields)
                 if (value := fields.get("draft_cache_layout")) is not JsonNull.NULL and value), "")
    allocator = next((str(model_fields[key]).strip().lower()
                      for key in ("declared_cache_allocator", "cache_allocator")
                      if (value := model_fields.get(key)) is not JsonNull.NULL and value), "")
    contiguous_components = False
    interleaved_components: Slot[bool] = EMPTY_SLOT
    for key in ("draft_cache_representations", "cache_representations"):
        value = runtime_fields.get(key, model_fields.get(key, JsonNull.NULL))
        if not isinstance(value, dict):
            continue
        contiguous_components |= _has_contiguous_components(
            value, draft_specific=key == "draft_cache_representations",
        )
        if not interleaved_components.present and isinstance(packed := value.get("mla_kv"), dict):
            interleaved_components = next(
                (Slot.of(bool(packed[flag])) for flag in ("token_interleaved", "token_fused", "interleaved")
                 if flag in packed),
                EMPTY_SLOT,
            )
    contiguous = any(
        value is not JsonNull.NULL and bool(value)
        for value in (runtime_fields.get("draft_cache_contiguous"), model_fields.get("draft_cache_contiguous"))
    )
    return _DraftCacheLayout(
        arch, name, contiguous, allocator, contiguous_components, interleaved_components,
    )


def _requires_draft_prolog(layout: _DraftCacheLayout) -> bool:
    if layout.arch not in _ASCEND_PROLOG_ARCHS or layout.contiguous or layout.name in _CONTIGUOUS_DRAFT_LAYOUTS:
        return False
    if layout.name in _STRIDED_DRAFT_LAYOUTS:
        return True
    return not layout.contiguous_components and layout.allocator == "paired_sfa"


def draft_cache_requires_prolog_v3(
    model: ModelSpec, runtime: Software | None = None, machine: Hardware | None = None,
) -> bool:
    """Whether the draft cache requires an MLA prolog writer."""
    return _requires_draft_prolog(_resolve_draft_cache_layout(model, runtime, machine))


def draft_cache_requires_prolog_v3_scatter(
    model: ModelSpec, runtime: Software | None = None, machine: Hardware | None = None,
    *, draft: DraftSpec | None = None, parallel: ParallelSpec | None = None,
) -> bool:
    """Whether a prolog writer stages through a workspace before scattering cache rows."""
    layout = _resolve_draft_cache_layout(model, runtime, machine)
    if not _requires_draft_prolog(layout):
        return False
    if layout.name in _INTERLEAVED_DRAFT_LAYOUTS:
        return True
    if layout.name in _COMPONENT_MAJOR_DRAFT_LAYOUTS:
        return False
    if layout.interleaved_components.present:
        return layout.interleaved_components.value
    if layout.arch != "A5" or "paired_sfa" not in {layout.allocator, layout.name}:
        return False

    parallel = parallel if parallel is not None else runtime.parallel if runtime is not None else None
    if parallel is not None and parallel.pcp > 1:
        return False
    if draft is None and model.auxiliary.present:
        aux = model.auxiliary.value
        if aux.dspark.present:
            draft = aux.dspark.value
        elif aux.mtp.present:
            draft = aux.mtp.value
    if draft is not None:
        if (draft.kv_lora_rank and draft.kv_lora_rank != DEFAULT_KV_LORA_RANK
                or draft.qk_rope_head_dim and draft.qk_rope_head_dim != DEFAULT_QK_ROPE_DIM):
            return False
        heads = draft.num_heads
    else:
        kv_dtype = model.kv_dtype.strip().lower()
        if kv_dtype and kv_dtype not in _FLASHMLA_STAGED_KV_DTYPES:
            return False
        heads = model.num_heads
    if heads <= 0:
        return True
    tp = max(1, parallel.tp) if parallel is not None else 1
    dcp = max(1, parallel.cp) if parallel is not None else 1
    local_heads = max(1, ceil(heads / tp))
    return local_heads in _FLASHMLA_STAGED_HEADS and local_heads * dcp in _FLASHMLA_STAGED_HEADS


def owned_rows(rows: int, parallel: ParallelSpec | None) -> int:
    """Rank-owned DCP row shard: ``ceil(rows / max(1, cp))``."""
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp) if parallel is not None else UNIT_CONTEXT_PARALLEL
    return int(ceil(int(rows) / cp))


def _store_dcp_degree(parallel: ParallelSpec | None, phase: str) -> int:
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp) if parallel is not None else UNIT_CONTEXT_PARALLEL
    declared_plan: str = parallel.cp_plan if parallel is not None else "dcp"
    plan = declared_plan or "dcp"
    if cp > UNIT_CONTEXT_PARALLEL and (
        plan == "dcp" or plan == "pcp_dcp" and phase not in {"prefill", "draft_prefill"}
    ):
        return cp
    return UNIT_CONTEXT_PARALLEL


def _owned_prefix(end: int, degree: int, block: int, rank: int) -> int:
    """Count rank-owned positions in the half-open prefix [0, end)."""
    cycles, tail = divmod(max(0, end), degree * block)
    return cycles * block + min(block, max(0, tail - rank * block))


def owned_scatter_rows(
    rows: int, rows_by_view: Sequence[int] | None, views: Sequence[RequestView] | None,
    contexts: Sequence[int] | None, parallel: ParallelSpec | None, block: int,
) -> int:
    """Worst-rank rows one draft layer stores under block ownership.

    A position block is owned atomically by one context rank, so the writer
    charges every row in that block to its owner.  ``ceil(rows / cp)`` would
    split one block across ranks and undercount the owner's write.
    """
    if not (rows_by_view and views and contexts):
        return owned_rows(rows, parallel)
    degrees = tuple(_store_dcp_degree(parallel, view.phase) for view in views)
    per_rank = [0] * max(degrees, default=UNIT_CONTEXT_PARALLEL)
    block = max(UNIT_CONTEXT_PARALLEL, int(block))
    for start, count, degree in zip(contexts, rows_by_view, degrees, strict=True):
        count = max(0, int(count))
        if not count:
            continue
        if degree <= UNIT_CONTEXT_PARALLEL:
            for rank in range(len(per_rank)):
                per_rank[rank] += count
        else:
            start = int(start)
            for rank in range(degree):
                per_rank[rank] += (
                    _owned_prefix(start + count, degree, block, rank) - _owned_prefix(start, degree, block, rank)
                )
    return max(per_rank, default=0)


def _masked_rows_by_view(rows_by_view: Sequence[int], valid_rows: int) -> tuple[int, ...]:
    remaining = max(0, int(valid_rows))
    masked = []
    for count in rows_by_view:
        take = min(remaining, max(0, int(count)))
        masked.append(take)
        remaining -= take
    return tuple(masked)


def _owned_masked_rows(
    valid_flags: Sequence[bool], rows_by_view: Sequence[int], views: Sequence[RequestView],
    contexts: Sequence[int], parallel: ParallelSpec | None, block: int,
) -> int:
    """Intersect per-row validity flags with DCP cache-store block ownership across views."""
    degrees = [_store_dcp_degree(parallel, view.phase) for view in views]
    max_degree = max(degrees, default=UNIT_CONTEXT_PARALLEL)
    interleave = max(UNIT_CONTEXT_PARALLEL, int(block))
    per_rank = [0] * max_degree
    offset = 0
    for start, count, degree in zip(contexts, rows_by_view, degrees, strict=True):
        span = max(0, int(count))
        view_flags = valid_flags[offset:offset + span]
        offset += span
        if degree <= UNIT_CONTEXT_PARALLEL:
            valid_in_view = sum(1 for ok in view_flags if ok)
            for rank in range(max_degree):
                per_rank[rank] += valid_in_view
            continue
        base_pos = int(start)
        for idx, ok in enumerate(view_flags):
            if ok:
                owner = ((base_pos + idx) // interleave) % degree
                per_rank[owner] += 1
    return max(per_rank, default=0)


def _layer_owned_rows(
    layer_valid: int | str | Sequence[int] | None, *, rows: int, rank_rows: int,
    rows_by_view: Sequence[int] | None, views: Sequence[RequestView] | None,
    contexts: Sequence[int] | None, parallel: ParallelSpec | None, block: int,
) -> int:
    match layer_valid:
        case None:
            return rank_rows
        case str() | bytes():
            layer_valid = int(layer_valid)
    if not isinstance(layer_valid, int):
        flags = tuple(bool(x) if isinstance(x, bool) else int(x) >= 0 for x in layer_valid[:int(rows)])
        if not any(flags):
            return 0
        if len(flags) >= int(rows) and all(flags):
            return rank_rows
        if rows_by_view and views and contexts:
            return min(rank_rows, _owned_masked_rows(flags, rows_by_view, views, contexts, parallel, block))
        return min(rank_rows, owned_rows(sum(1 for ok in flags if ok), parallel))
    v_rows = max(0, int(layer_valid))
    if v_rows <= 0:
        return 0
    if v_rows >= int(rows):
        return rank_rows
    if rows_by_view and views and contexts:
        masked = _masked_rows_by_view(rows_by_view, v_rows)
        return min(rank_rows, owned_scatter_rows(v_rows, masked, views, contexts, parallel, block))
    return min(rank_rows, owned_rows(v_rows, parallel))


def _resolve_prolog_heads_and_dims(draft: DraftSpec, parallel: ParallelSpec | None) -> tuple[int, int]:
    tp = max(UNIT_CONTEXT_PARALLEL,
             parallel.tp if parallel is not None else UNIT_CONTEXT_PARALLEL)
    raw_heads = draft.num_heads
    local_heads = max(1, int(ceil(raw_heads / tp))) if raw_heads > 0 else 0
    raw_nope = draft.qk_nope_head_dim
    if raw_nope > 0:
        return local_heads, raw_nope
    head_dim = draft.head_dim
    rope_dim = draft.qk_rope_head_dim
    fallback_nope = max(0, head_dim - rope_dim) if local_heads > 0 and head_dim > 0 else 0
    return local_heads, fallback_nope


def _prepared_prolog_heads(local_heads: int, prolog_dtype: str) -> int:
    """Reference ``mla_v1.py:1082,2098`` BF16 next-power-of-2 head padding."""
    if local_heads > 0 and prolog_dtype == "bf16":
        return 1 << (local_heads - 1).bit_length()
    return local_heads


def _resolve_prolog_dtypes(model: ModelSpec, draft: DraftSpec) -> tuple[str, bool]:
    quant = model.quant.value
    qa_fmt = quant.format_for("mla.q_a")
    kva_fmt = quant.format_for("mla.kv_a")
    qb_fmt = quant.format_for("mla.q_b")
    mla_format = qa_fmt if qa_fmt == kva_fmt == qb_fmt else quant.format_for("mla")
    is_mxfp8 = mla_format == "fp8_e4m3"
    qa_dtype = compute_dtype_for(quant, "mla.q_a")[0]
    kva_dtype = compute_dtype_for(quant, "mla.kv_a")[0]
    qb_dtype = compute_dtype_for(quant, "mla.q_b")[0]
    prolog_dtype = (
        qa_dtype if qa_dtype == kva_dtype == qb_dtype
        else compute_dtype_for(quant, "mla")[0]
    ) or draft.activation_dtype
    return prolog_dtype, is_mxfp8


def _build_prolog_quant_op(
    *, name: str, norm_id: str, draft: DraftSpec, rows: int, prolog_dtype: str,
    activation_bytes: float, layer_common: _OpContext,
) -> tuple[OpSpec | None, float]:
    """Emit dynamic activation quantizer before quantized PrologV3 (``mla_v1.py:2335-2351``)."""
    hidden = int(draft.hidden_size)
    if rows <= 0 or prolog_dtype not in {"fp8_e4m3", "int8"}:
        return None, rows * hidden * activation_bytes
    if prolog_dtype == "fp8_e4m3":
        group_size = MXFP8_QUANT_GROUP_SIZE
        scale_fmt = "fp8_e8m0"
        scale_per_group = MXFP8_SCALE_BYTES
    else:
        group_size = max(1, hidden)
        scale_fmt = "fp32"
        scale_per_group = INT8_SCALE_BYTES
    groups_per_row = int(ceil(hidden / group_size))
    groups = rows * groups_per_row
    scale_bytes = groups * scale_per_group
    quant_out_bytes = rows * hidden * int(dtype_bytes(prolog_dtype)) + scale_bytes
    read_bytes = rows * hidden * activation_bytes
    vec_ops = QUANT_VEC_OPS_PER_ELEM * rows * hidden - groups + QUANT_VEC_OPS_PER_GROUP * groups
    quant_op = vector_op(
        op_id=name + ".mla_prolog_v3.quantize", deps=(norm_id,),
        elements=rows * hidden, ops_per_element=0, vector_ops_override=Slot.of(vec_ops),
        dtype=draft.activation_dtype, family="quantize", recipe=DYNAMIC_QUANT_RECIPE,
        shape=Slot.of((rows, hidden)), read_bytes_override=Slot.of(read_bytes),
        write_bytes_override=Slot.of(quant_out_bytes), returns=("activation_scales",),
        **layer_common,
    )
    quant_op = quant_op.with_ports(replace(
        quant_op.ports, primary_output=Slot.of(PortName("payload")),
    )).with_quant(replace(
        quant_op.quant,
        input_format=Slot.of(op_enums.parse_numeric_format(draft.activation_dtype)),
        output_format=Slot.of(op_enums.parse_numeric_format(prolog_dtype)),
        activation_group_size=Slot.of(group_size),
        activation_scale_shape=Slot.of((rows, groups_per_row)),
        activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_fmt)),
        activation_scale_bytes=Slot.of(scale_bytes),
    ))
    return quant_op, quant_out_bytes


def _build_prolog_v3_op(
    *, name: str, input_id: str, token_input_bytes: float, prolog_dtype: str,
    is_mxfp8: bool, model: ModelSpec, draft: DraftSpec, rows: int, query_rows: int,
    parallel: ParallelSpec | None, kv_width: int, row_bytes: int, layer_rank_rows: int,
    staging_scatter: bool, layer_common: _OpContext,
) -> OpSpec:
    do_rope = bool(draft.qk_rope_head_dim > 0)
    # CANN op-plugin npu_mla_prolog_v3 dispatches aclnnMlaPrologV3WeightNz
    # for BF16/INT8/MXFP8 doRope=True; V4WeightNz is the 9-input doRope=False ABI.
    native_kind = PROLOG_V4_NATIVE_KIND if (is_mxfp8 and not do_rope) else PROLOG_NATIVE_KIND
    qkv_width = draft.q_lora_rank + kv_width
    local_heads, qk_nope_head_dim = _resolve_prolog_heads_and_dims(draft, parallel)
    prepared_heads = _prepared_prolog_heads(local_heads, prolog_dtype)
    qk_head_dim = qk_nope_head_dim + draft.qk_rope_head_dim
    qa_kva_flops = TWO_CACHE_COMPONENTS * rows * qkv_width * draft.hidden_size
    qb_flops = TWO_CACHE_COMPONENTS * rows * prepared_heads * draft.q_lora_rank * qk_head_dim
    uk_flops = TWO_CACHE_COMPONENTS * rows * prepared_heads * qk_nope_head_dim * draft.kv_lora_rank
    total_flops = qa_kva_flops + qb_flops + uk_flops
    matrix_flops: tuple[tuple[str, float], ...]
    if prolog_dtype == "bf16":
        matrix_flops = (("bf16", total_flops),) if total_flops else ()
    else:
        matrix_flops = tuple(
            (dt, fl) for dt, fl in ((prolog_dtype, qa_kva_flops + qb_flops), ("bf16", uk_flops))
            if fl
        )
    if rows > 0:
        weight_bytes = (
            model.quant.value.matrix_bytes(draft.q_lora_rank, draft.hidden_size, "mla.q_a")
            + model.quant.value.matrix_bytes(kv_width, draft.hidden_size, "mla.kv_a")
            + (
                model.quant.value.matrix_bytes(prepared_heads * qk_head_dim, draft.q_lora_rank, "mla.q_b")
                if prepared_heads and qk_head_dim else 0
            )
            + prepared_heads * qk_nope_head_dim * draft.kv_lora_rank * KV_ROW_BYTES_PER_ELEMENT
        )
        gamma_bytes = (draft.q_lora_rank + draft.kv_lora_rank) * KV_ROW_BYTES_PER_ELEMENT
        rope_table_bytes = (
            ROPE_TRIG_TABLES * rows * draft.qk_rope_head_dim * KV_ROW_BYTES_PER_ELEMENT
            if do_rope else 0
        )
        slot_index_bytes = rows * SLOT_INDEX_BYTES
    else:
        weight_bytes = gamma_bytes = rope_table_bytes = slot_index_bytes = 0
    kv_write_rows = rows if staging_scatter else layer_rank_rows
    kv_write_bytes = kv_write_rows * row_bytes
    # MM4 w_uk publishes BF16 query_out via Cube fixpipe (not AIV mte3).
    q_nope_out_bytes = rows * prepared_heads * draft.kv_lora_rank * KV_ROW_BYTES_PER_ELEMENT
    q_rope_out_bytes = (
        rows * prepared_heads * (draft.qk_rope_head_dim if do_rope else 0)
        * KV_ROW_BYTES_PER_ELEMENT
    )
    mte2_bytes = token_input_bytes + weight_bytes + gamma_bytes + rope_table_bytes + slot_index_bytes
    mte3_bytes = kv_write_bytes + q_rope_out_bytes
    hbm_bytes = mte2_bytes + q_nope_out_bytes + mte3_bytes
    pre_qb_vec_ops = rows * (
        NORM_OPS * (draft.q_lora_rank + draft.kv_lora_rank)
        + (ROPE_OPS * draft.qk_rope_head_dim if do_rope else 0)
    )
    q_rope_vec_ops = rows * (ROPE_OPS * prepared_heads * draft.qk_rope_head_dim if do_rope else 0)
    vector_ops = pre_qb_vec_ops + q_rope_vec_ops
    fused_members: tuple[str, ...]
    if prepared_heads > 0:
        fused_members = (
            ("qkv_a", "q_b", "w_uk", "kv_norm", "kv_rope", "q_rope")
            if do_rope else ("qkv_a", "q_b", "w_uk", "kv_norm")
        )
    else:
        fused_members = ("qkv_a", "kv_norm", "kv_rope") if do_rope else ("qkv_a", "kv_norm")
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp) if parallel is not None else UNIT_CONTEXT_PARALLEL
    return OpSpec(
        op_id=name + ".mla_prolog_v3", deps=(input_id,),
        recipe=PROLOG_RECIPE, family="mla",
        semantic_shape=(rows, qkv_width), local_shape=(rows, qkv_width),
        padded_shape=(rows, qkv_width), launch_shape=(rows, qkv_width),
        flops=total_flops, vector_ops=vector_ops,
        matrix_flops_typed=tuple(DTypeFlops(DTypeCode(code), amount) for code, amount in matrix_flops),
        hbm_bytes=hbm_bytes, mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes,
        dtype=prolog_dtype, precision_abi=EMPTY_SLOT,
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                do_rope=Slot.of(do_rope), prepared_heads=Slot.of(prepared_heads),
                direct_cache_write=Slot.of(not staging_scatter), context_rows=Slot.of(rows),
                query_rows=Slot.of(query_rows),
                attention_contract=Slot.of(NativeAttentionContract(
                    SymbolName(native_kind), AttentionKernelSpec(
                        variant="mla_prolog", phase="prefill", query_tokens=rows, num_q_heads=local_heads,
                        head_dim=qk_head_dim, v_head_dim=draft.kv_lora_rank, query_dtype=prolog_dtype,
                        prolog=Slot.of(MlaPrologParams(
                            draft.hidden_size, draft.q_lora_rank, draft.kv_lora_rank,
                            qk_nope_head_dim, draft.qk_rope_head_dim, do_rope=do_rope,
                        )),
                    ),
                )),
            ),
            fusion=OpFusionContract(fused_members=fused_members),
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(native_kind)),
                native_source=Slot.of(DeclarationSource(
                    "draft_context_mla_prolog", repository=_CONTEXT_SOURCE.repository,
                    revision=_CONTEXT_SOURCE.revision, path=_CONTEXT_SOURCE.relative_path,
                    symbol="exec_context_kv_prolog_v3",
                )),
                timing_boundary=Slot.of("expanded_semantic_operator"),
            ),
            memory=OpMemoryContract(kv_row_bytes=Slot.of(float(row_bytes))),
        ),
        quant=OpQuantContract(fixpipe_bytes=Slot.of(float(q_nope_out_bytes))),
        sharding=OpShardingContract(
            local_heads=Slot.of(local_heads), data_parallel_context=Slot.of(cp),
            dcp_degree=Slot.of(cp), dcp_row_shard=Slot.of(layer_rank_rows),
            rank_owned_rows=Slot.of(layer_rank_rows),
        ),
        **layer_common,
    )


def _emit_context_query_ready(
    ops: list[OpSpec], *, deps: tuple[str, ...], rows: int, query_rows: int,
    prefix: str, draft: DraftSpec, common: _OpContext,
) -> str:
    """Emit query embedding only when query_rows > 0, then return the ready barrier op_id."""
    if int(query_rows) > 0:
        embedding = vector_op(
            op_id=prefix + "query_embedding", deps=(), elements=query_rows * draft.hidden_size,
            ops_per_element=0, dtype="bf16", family="embedding",
            recipe="draft_query_embedding", **common)
        ready = barrier_op(
            op_id=prefix + "context_query_ready", deps=(*deps, embedding.op_id),
            recipe="draft_context_query_ready", shape=(rows, query_rows), **common)
        ops.extend((embedding, ready))
        return ready.op_id
    ready = barrier_op(
        op_id=prefix + "context_query_ready", deps=tuple(deps),
        recipe="draft_context_query_ready", shape=(rows, 0), **common)
    ops.append(ready)
    return ready.op_id


def prepare(
    ops: list[OpSpec], *, projection: OpSpec, model: ModelSpec, draft: DraftSpec,
    rows: int, query_rows: int, prefix: str, stage: int, requests: tuple[str, ...],
    parallel: ParallelSpec | None = None, rows_by_view: Sequence[int] | None = None,
    views: Sequence[RequestView] | None = None, contexts: Sequence[int] | None = None,
    block: int = UNIT_CONTEXT_PARALLEL, use_prolog_v3: bool = True,
    layer_slot_valid_rows: Sequence[int | Sequence[int] | None] | None = None,
    requires_staging_scatter: bool | None = None,
    runtime: Software | None = None, machine: Hardware | None = None,
) -> str:
    proj_mode = (draft.context_projection_mode or "none").strip()
    common: _OpContext
    if proj_mode == "shared_compressed_kv":
        common = dict(stage=stage, layer=-1, requests=requests, phase="draft")
        return _emit_context_query_ready(
            ops, deps=(projection.op_id,), rows=rows, query_rows=query_rows,
            prefix=prefix, draft=draft, common=common)
    if draft.attention_kind == "gqa" or proj_mode in {"fused_kv_bank", "per_layer_qkv"}:
        from mindie_agent.sim.prediction.frontend.draft_gqa_builders import (
            prepare_gqa_context,
        )
        ready: str = prepare_gqa_context(
            ops,
            projection=projection,
            model=model,
            draft=draft,
            rows=rows,
            query_rows=query_rows,
            prefix=prefix,
            stage=stage,
            requests=requests,
            parallel=parallel,
            owned_scatter_rows_fn=owned_scatter_rows,
            rows_by_view=rows_by_view,
            views=views,
            contexts=contexts,
            block=block,
            layer_slot_valid_rows=layer_slot_valid_rows,
        )
        return ready
    common = dict(stage=stage, layer=-1, requests=requests, phase="draft")
    norm = vector_op(
        op_id=prefix + "context_norm", deps=(projection.op_id,),
        elements=rows * draft.hidden_size, ops_per_element=NORM_OPS,
        dtype="bf16", family="rmsnorm", recipe="draft_context_norm", **common)
    ops.append(norm)
    kv_width = draft.kv_lora_rank + draft.qk_rope_head_dim
    row_bytes = kv_width * KV_ROW_BYTES_PER_ELEMENT
    rank_rows = owned_scatter_rows(
        rows, rows_by_view, views, contexts, parallel, block)
    activation_bytes = dtype_bytes(draft.activation_dtype)
    staging_scatter = (
        bool(requires_staging_scatter)
        if requires_staging_scatter is not None
        else draft_cache_requires_prolog_v3_scatter(
            model, runtime=runtime, machine=machine, draft=draft, parallel=parallel,
        )
    )
    prolog_dtype, is_mxfp8 = _resolve_prolog_dtypes(model, draft)
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp) if parallel is not None else UNIT_CONTEXT_PARALLEL
    stores = []
    for layer in range(draft.layers):
        layer_valid = None
        if layer_slot_valid_rows is not None:
            layer_valid = (
                layer_slot_valid_rows[layer]
                if layer < len(layer_slot_valid_rows)
                else None
            )
            if layer_valid is None:
                continue
        layer_rank_rows = _layer_owned_rows(
            layer_valid, rows=rows, rank_rows=rank_rows,
            rows_by_view=rows_by_view, views=views, contexts=contexts,
            parallel=parallel, block=block,
        )
        name = prefix + f"context_kv{layer}"
        layer_common: _OpContext = {**common, "layer": layer}
        qkv_width = (draft.q_lora_rank + draft.kv_lora_rank
                     + draft.qk_rope_head_dim)
        if use_prolog_v3:
            quant_op, token_input_bytes = _build_prolog_quant_op(
                name=name, norm_id=norm.op_id, draft=draft, rows=rows,
                prolog_dtype=prolog_dtype, activation_bytes=activation_bytes,
                layer_common=layer_common,
            )
            if quant_op is not None:
                ops.append(quant_op)
            prolog = _build_prolog_v3_op(
                name=name,
                input_id=quant_op.op_id if quant_op is not None else norm.op_id,
                token_input_bytes=token_input_bytes,
                prolog_dtype=prolog_dtype, is_mxfp8=is_mxfp8,
                model=model, draft=draft,
                rows=rows, query_rows=query_rows, parallel=parallel,
                kv_width=kv_width, row_bytes=row_bytes,
                layer_rank_rows=layer_rank_rows,
                staging_scatter=staging_scatter,
                layer_common=layer_common,
            )
            ops.append(prolog)
            if not staging_scatter:
                stores.append(prolog.op_id)
                continue
            kv_ready = prolog.op_id
        else:
            qkv_proj = gemm_op(
                op_id=name + ".qkv_a", deps=(norm.op_id,),
                m=rows, n=qkv_width, k=draft.hidden_size, quant=model.quant.value,
                category="mla", family="gemm", recipe="draft_context_qkv_a",
                **layer_common)
            kv_norm = vector_op(
                op_id=name + ".kv_norm", deps=(qkv_proj.op_id,),
                elements=rows * draft.kv_lora_rank, ops_per_element=NORM_OPS,
                dtype=draft.activation_dtype, family="rmsnorm",
                recipe="draft_context_kv_norm", **layer_common)
            ops.extend((qkv_proj, kv_norm))
            kv_ready = kv_norm.op_id
            if draft.qk_rope_head_dim:
                kv_rope = vector_op(
                    op_id=name + ".kv_rope", deps=(kv_norm.op_id,),
                    elements=rows * draft.qk_rope_head_dim,
                    ops_per_element=ROPE_OPS, dtype=draft.activation_dtype,
                    family="rotary", recipe="draft_context_kv_rope",
                    **layer_common)
                ops.append(kv_rope)
                kv_ready = kv_rope.op_id
        stored = cache_store_op(
            op_id=name + ".kv_scatter", deps=(kv_ready,), rows=layer_rank_rows,
            row_bytes=row_bytes, dtype="bf16", kind="mla",
            recipe=SCATTER_RECIPE,
            execution=OpExecutionContract(
                attention=OpAttentionContract(
                    cache_epilog=Slot.of(SymbolName(SCATTER_NATIVE_KIND)), context_rows=Slot.of(rows),
                ),
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(SCATTER_NATIVE_KIND))),
                memory=OpMemoryContract(kv_row_bytes=Slot.of(float(row_bytes))),
            ),
            ports=OpPortContract(tensor_inputs=(TensorGeometry(
                PortName("kv"), shape=Slot.of((layer_rank_rows, kv_width)), producer=Slot.of(NodeId(kv_ready)),
            ),)),
            sharding=OpShardingContract(
                dcp_row_shard=Slot.of(layer_rank_rows), dcp_degree=Slot.of(cp),
                rank_owned_rows=Slot.of(layer_rank_rows),
            ),
            **layer_common,
        )
        ops.append(stored)
        stores.append(stored.op_id)
    return _emit_context_query_ready(
        ops, deps=tuple(stores) or (norm.op_id,), rows=rows, query_rows=query_rows,
        prefix=prefix, draft=draft, common=common)
