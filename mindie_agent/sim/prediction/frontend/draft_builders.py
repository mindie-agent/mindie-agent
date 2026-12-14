# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical context-KV graphs for external block drafters via pure SSA LogicalOpNode cores."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil, prod
from typing import TYPE_CHECKING, Final

from mindie_agent.sim.ir import leaf_specs, op_contracts, op_enums, op_execution_contracts
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    MemoryAccessDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import dspark_draft_builders as _dspark
from mindie_agent.sim.prediction.frontend.dspark_draft_builders import (
    MARKOV_ARGMAX_ABI,
    MARKOV_MASKED_FILL_ABI,
    MARKOV_NE_ABI,
    markov_sampling_abis_sealed,
)
from mindie_agent.sim.prediction.frontend.dspark_draft_builders import (
    OpContext as _OpContext,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import (
    ABI_V3_NZ,
    ABI_V4_NZ,
    DEFAULT_KV_LORA_RANK,
    DEFAULT_QK_ROPE_DIM,
)
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import (
    SCATTER_CACHE_ABI,
    WEIGHT_QUANT_BF16,
    WEIGHT_QUANT_INT8,
    WEIGHT_QUANT_MXFP8,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model_types import CacheRegionFormatSpec
    from mindie_agent.sim.schema.workload import RequestView

SOURCE_REF = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/attention/mla_v1.py",
    source_sha256="f7f672e001651a748d2e88ef0f36797ef78db63321ac657f1c7a944c0f561c22",
)
PROLOG_NATIVE_KIND = ABI_V3_NZ
PROLOG_V4_NATIVE_KIND = ABI_V4_NZ
SCATTER_NATIVE_KIND = SCATTER_CACHE_ABI
KV_ROW_BYTES_PER_ELEMENT = int(dtype_bytes("bf16"))
UNIT_CONTEXT_PARALLEL = 1
TWO_CACHE_COMPONENTS = 2

_CONTEXT_SOURCE = SourceRef(
    repository=SOURCE_REF.repository,
    revision="nightly-ci-main-a5-openeuler-cann9.2.1-20261111",
    relative_path="vllm_ascend/models/kimi_k3/kimi_k3_dspark.py",
    source_sha256="",
)

__all__ = [
    "MARKOV_ARGMAX_ABI",
    "MARKOV_MASKED_FILL_ABI",
    "MARKOV_NE_ABI",
    "markov_sampling_abis_sealed",
]

_ASCEND_PROLOG_ARCHS: Final = frozenset({"", "A2", "A3", "A5"})
_FLASHMLA_STAGED_HEADS: Final = frozenset({8, 12, 64, 96})
_FLASHMLA_STAGED_KV_DTYPES: Final = frozenset({"bf16", "bfloat16", "fp16", "float16"})
_CONTIGUOUS_DRAFT_LAYOUTS: Final = frozenset({
    "split_contiguous", "contiguous_components", "contiguous_tuple",
    "component", "two_contiguous", "contiguous",
})
_COMPONENT_MAJOR_DRAFT_LAYOUTS: Final = frozenset({"component_major", "strided_component_major"})
_INTERLEAVED_DRAFT_LAYOUTS: Final = frozenset({"token_fused", "token_interleaved", "combined"})
_STRIDED_DRAFT_LAYOUTS: Final = _COMPONENT_MAJOR_DRAFT_LAYOUTS | _INTERLEAVED_DRAFT_LAYOUTS | {"strided", "paired_sfa"}


@dataclass(frozen=True, slots=True)
class _DraftCacheLayout:
    arch: str
    name: str
    contiguous: bool
    allocator: str
    contiguous_components: bool
    interleaved_components: Slot[bool]


def _logical_role(phase: str) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_draft_phase:{phase}")


def declare_keypool_mtp_cache(model: ModelSpec) -> ModelSpec:
    """Declare the floating MLA cache for the native RoPE-free KeyPool MTP caller."""
    if not model.auxiliary.present or not model.auxiliary.value.mtp.present:
        return model
    auxiliary = model.auxiliary.value
    draft = auxiliary.mtp.value
    if (draft.kind != "mtp" or draft.attention_kind != "mla" or draft.independent_context
            or draft.activation_dtype != "bf16" or not draft.weight_category or draft.kv_dtype
            or model.quant.value.format_for(draft.weight_category) != "bf16" or not draft.layer_plans
            or not all(
                p.mla_variant == "latent_mla" and p.cache_kind == "dense"
                and p.index_kpool_compress and not p.qk_rope_head_dim
                for p in draft.layer_plans
            )):
        return model
    return replace(model, auxiliary=Slot.of(replace(auxiliary, mtp=Slot.of(replace(draft, kv_dtype="bf16")))))


def _has_contiguous_components(
    regions: tuple[CacheRegionFormatSpec, ...], *, draft_specific: bool,
) -> bool:
    keys = {entry.region_key for entry in regions}
    legacy_pair = draft_specific and len(regions) == TWO_CACHE_COMPONENTS and "mla_kv" not in keys
    paired = legacy_pair or {"mla_nope", "mla_rope"} <= keys or {"nope", "rope"} <= keys
    if paired and all(entry.storage_layout.strip().lower() not in _STRIDED_DRAFT_LAYOUTS for entry in regions):
        return True
    if draft_specific:
        for entry in regions:
            if entry.region_key == "mla_kv" and entry.storage_layout.strip().lower() in _CONTIGUOUS_DRAFT_LAYOUTS:
                return True
    return False


def _resolve_draft_cache_layout(model: ModelSpec, machine: Hardware | None) -> _DraftCacheLayout:
    policy = model.cache_policy
    arch = machine.arch_family.strip().upper() if machine is not None else ""
    if not arch and machine is not None and machine.dies:
        arch = machine.dies[0].arch_family.strip().upper()
    allocator = (policy.declared_cache_allocator or policy.cache_allocator).strip().lower()
    name = ""
    contiguous_components = False
    interleaved_components: Slot[bool] = EMPTY_SLOT
    for regions, draft_specific in (
        (policy.draft_cache_representations, True),
        (policy.cache_representations, False),
    ):
        if not regions:
            continue
        contiguous_components |= _has_contiguous_components(regions, draft_specific=draft_specific)
        for entry in regions:
            if entry.region_key != "mla_kv":
                continue
            layout_name = entry.storage_layout.strip().lower()
            if not name and layout_name:
                name = layout_name
            if not interleaved_components.present:
                if layout_name in _INTERLEAVED_DRAFT_LAYOUTS:
                    interleaved_components = Slot.of(True)
                elif layout_name in _COMPONENT_MAJOR_DRAFT_LAYOUTS:
                    interleaved_components = Slot.of(False)
    contiguous = name in _CONTIGUOUS_DRAFT_LAYOUTS
    return _DraftCacheLayout(arch, name, contiguous, allocator, contiguous_components, interleaved_components)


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
    del runtime
    return _requires_draft_prolog(_resolve_draft_cache_layout(model, machine))


def draft_cache_requires_prolog_v3_scatter(
    model: ModelSpec, runtime: Software | None = None, machine: Hardware | None = None,
    *, draft: DraftSpec | None = None, parallel: ParallelSpec | None = None,
) -> bool:
    """Whether a prolog writer stages through a workspace before scattering cache rows."""
    layout = _resolve_draft_cache_layout(model, machine)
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
        draft = aux.dspark.value if aux.dspark.present else aux.mtp.value if aux.mtp.present else None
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
    plan = parallel.cp_plan if parallel is not None else "dcp"
    if cp > UNIT_CONTEXT_PARALLEL and (plan == "dcp" or plan == "pcp_dcp" and phase not in {"prefill", "draft_prefill"}):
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
    """Worst-rank rows one draft layer stores under block ownership."""
    if not (rows_by_view and views and contexts):
        return owned_rows(rows, parallel)
    degrees = tuple(_store_dcp_degree(parallel, view.phase) for view in views)
    per_rank, blk = [0] * max(degrees, default=UNIT_CONTEXT_PARALLEL), max(UNIT_CONTEXT_PARALLEL, int(block))
    for start, count, degree in zip(contexts, rows_by_view, degrees, strict=True):
        cnt = max(0, int(count))
        if not cnt:
            continue
        if degree <= UNIT_CONTEXT_PARALLEL:
            for rank in range(len(per_rank)):
                per_rank[rank] += cnt
        else:
            st = int(start)
            for rank in range(degree):
                per_rank[rank] += _owned_prefix(st + cnt, degree, blk, rank) - _owned_prefix(st, degree, blk, rank)
    return max(per_rank, default=0)


def _masked_rows_by_view(rows_by_view: Sequence[int], valid_rows: int) -> tuple[int, ...]:
    remaining, masked = max(0, int(valid_rows)), list[int]()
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
    max_degree, interleave = max(degrees, default=UNIT_CONTEXT_PARALLEL), max(UNIT_CONTEXT_PARALLEL, int(block))
    per_rank, offset = [0] * max_degree, 0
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
                per_rank[((base_pos + idx) // interleave) % degree] += 1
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
        return min(rank_rows, owned_scatter_rows(v_rows, _masked_rows_by_view(rows_by_view, v_rows), views, contexts, parallel, block))
    return min(rank_rows, owned_rows(v_rows, parallel))


def _resolve_prolog_heads_and_dims(draft: DraftSpec, parallel: ParallelSpec | None) -> tuple[int, int]:
    tp = max(UNIT_CONTEXT_PARALLEL, parallel.tp if parallel is not None else UNIT_CONTEXT_PARALLEL)
    local_heads = max(1, int(ceil(draft.num_heads / tp))) if draft.num_heads > 0 else 0
    if draft.qk_nope_head_dim > 0:
        return local_heads, draft.qk_nope_head_dim
    fallback_nope = max(0, draft.head_dim - draft.qk_rope_head_dim) if local_heads > 0 and draft.head_dim > 0 else 0
    return local_heads, fallback_nope


def _prepared_prolog_heads(local_heads: int, prolog_dtype: str) -> int:
    """Reference ``mla_v1.py:1082,2098`` BF16 next-power-of-2 head padding."""
    return (1 << (local_heads - 1).bit_length()) if local_heads > 0 and prolog_dtype == "bf16" else local_heads


def _build_prolog_v3_logical(
    *, name: str, input_id: str, prolog_dtype: str, is_mxfp8: bool, draft: DraftSpec,
    rows: int, query_rows: int, parallel: ParallelSpec | None, row_bytes: int,
    layer_rank_rows: int, staging_scatter: bool, layer_common: _OpContext,
    publish_query_ports: bool = False,
) -> LogicalOpNode:
    """Emit pure SSA MlaPrologV3 ``LogicalOpNode``."""
    do_rope = bool(draft.qk_rope_head_dim > 0)
    native_kind = PROLOG_V4_NATIVE_KIND if (is_mxfp8 and not do_rope) else PROLOG_NATIVE_KIND
    weight_quant_mode = WEIGHT_QUANT_MXFP8 if is_mxfp8 else WEIGHT_QUANT_INT8 if prolog_dtype == "int8" else WEIGHT_QUANT_BF16
    local_heads, qk_nope_head_dim = _resolve_prolog_heads_and_dims(draft, parallel)
    prepared_heads = _prepared_prolog_heads(local_heads, prolog_dtype)
    qk_head_dim = qk_nope_head_dim + draft.qk_rope_head_dim
    q_nope_out_bytes = rows * prepared_heads * draft.kv_lora_rank * KV_ROW_BYTES_PER_ELEMENT
    geometry = leaf_specs.AttentionKernelSpec(
        variant="mla_prolog", phase="prefill", query_tokens=rows, num_q_heads=prepared_heads,
        head_dim=qk_head_dim, v_head_dim=draft.kv_lora_rank, query_dtype=parse_dtype_code(prolog_dtype),
        output_dtype=parse_dtype_code(draft.activation_dtype),
        prolog=Slot.of(leaf_specs.MlaPrologParams(
            draft.hidden_size, draft.q_lora_rank, draft.kv_lora_rank,
            qk_nope_head_dim, draft.qk_rope_head_dim, weight_quant_mode=weight_quant_mode, do_rope=do_rope,
        )),
    )
    fused_members: tuple[str, ...]
    if prepared_heads > 0:
        fused_members = ("qkv_a", "q_b", "w_uk", "kv_norm", "kv_rope", "q_rope") if do_rope else ("qkv_a", "q_b", "w_uk", "kv_norm")
    else:
        fused_members = ("qkv_a", "kv_norm", "kv_rope") if do_rope else ("qkv_a", "kv_norm")
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp) if parallel is not None else UNIT_CONTEXT_PARALLEL
    builder = LogicalGraphBuilder(
        prefix=name, layer_idx=layer_common["layer"], role=_logical_role(layer_common["phase"]),
        stage=layer_common["stage"], requests=layer_common["requests"],
    )
    act_code = parse_dtype_code(draft.activation_dtype)
    h_in = builder.input("x", (rows, draft.hidden_size), act_code, producer=NodeId(input_id))
    native_contract = Slot.of(op_execution_contracts.NativeAttentionContract(SymbolName(native_kind), geometry))
    builder.attention(h_in, kind="mla_prolog", output_dtype=Slot.of(parse_dtype_code(prolog_dtype)), attention_contract=native_contract, name="mla_prolog_v3")
    (node,) = builder.emit_logical_nodes()
    eff_ports, eff_outputs = replace(node.ports, input_bindings=EMPTY_SLOT), node.logical_outputs
    if publish_query_ports:
        qkv_width, eb = draft.q_lora_rank + draft.kv_lora_rank + draft.qk_rope_head_dim, dtype_bytes(act_code.value)
        q_out_s, q_rope_s = (rows, prepared_heads, draft.kv_lora_rank), (rows, prepared_heads, draft.qk_rope_head_dim)
        eff_ports = replace(eff_ports, primary_output=Slot.of(PortName("output")), tensor_outputs=(
            TensorGeometry(PortName("output"), Slot.of(act_code), Slot.of((rows, qkv_width))),
            TensorGeometry(PortName("query_out"), Slot.of(act_code), Slot.of(q_out_s)),
            TensorGeometry(PortName("query_rope_out"), Slot.of(act_code), Slot.of(q_rope_s)),
        ))
        eff_outputs = (
            TensorSpec("output", (rows, qkv_width), act_code, round(rows * qkv_width * eb)),
            TensorSpec("query_out", q_out_s, act_code, round(prod(q_out_s) * eb)),
            TensorSpec("query_rope_out", q_rope_s, act_code, round(prod(q_rope_s) * eb)),
        )
    return replace(
        node, semantic_kind="mla", logical_outputs=eff_outputs, ports=eff_ports,
        execution=op_execution_contracts.OpExecutionContract(
            attention=op_execution_contracts.OpAttentionContract(do_rope=Slot.of(do_rope), prepared_heads=Slot.of(prepared_heads), direct_cache_write=Slot.of(not staging_scatter), context_rows=Slot.of(rows), query_rows=Slot.of(query_rows), attention_contract=native_contract),
            fusion=op_execution_contracts.OpFusionContract(fused_members=fused_members),
            lowering=op_execution_contracts.OpLoweringContract(
                native_kind=Slot.of(SymbolName(native_kind)),
                native_source=Slot.of(DeclarationSource("draft_context_mla_prolog", repository=_CONTEXT_SOURCE.repository, revision=_CONTEXT_SOURCE.revision, path=_CONTEXT_SOURCE.relative_path, symbol="exec_context_kv_prolog_v3")),
                timing_boundary=Slot.of("expanded_semantic_operator"),
            ),
            memory=op_execution_contracts.OpMemoryContract(kv_row_bytes=Slot.of(float(row_bytes))),
        ),
        quant=op_contracts.OpQuantContract(input_dtype=Slot.of(act_code), fixpipe_bytes=Slot.of(float(q_nope_out_bytes))),
        sharding=op_contracts.OpShardingContract(local_heads=Slot.of(local_heads), data_parallel_context=Slot.of(cp), dcp_degree=Slot.of(cp), dcp_row_shard=Slot.of(layer_rank_rows), rank_owned_rows=Slot.of(layer_rank_rows)),
    )


def _build_kv_scatter_logical(
    *, prefix: str, source_id: str, rows: int, layer_rank_rows: int, kv_width: int,
    row_bytes: int, dtype: str, cp: int, layer_common: _OpContext,
) -> LogicalOpNode:
    clamped = max(0, int(layer_rank_rows))
    shape, dt_code = (max(1, clamped), max(1, int(row_bytes))), parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        layer_idx=layer_common["layer"], role=_logical_role(layer_common["phase"]),
        stage=layer_common["stage"], requests=layer_common["requests"],
    )
    builder.cache_store(builder.input("x", shape, dt_code, producer=NodeId(source_id)), kind="cache_store", cache_kind=Slot.of("mla"), row_bytes=Slot.of(row_bytes), output_dtype=Slot.of(dt_code), name=prefix + ".kv_scatter")
    (node,) = builder.emit_logical_nodes()
    return replace(
        node, data_deps=(source_id,),
        ports=op_contracts.OpPortContract(tensor_inputs=(TensorGeometry(PortName("kv"), shape=Slot.of((clamped, kv_width)), producer=Slot.of(NodeId(source_id))),)),
        execution=op_execution_contracts.OpExecutionContract(
            attention=op_execution_contracts.OpAttentionContract(cache_kind=Slot.of("mla"), cache_visible=Slot.of(True), cache_epilog=Slot.of(SymbolName(SCATTER_NATIVE_KIND)), context_rows=Slot.of(rows)),
            lowering=op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName(SCATTER_NATIVE_KIND))),
            memory=op_execution_contracts.OpMemoryContract(cache_row_bytes=Slot.of(float(row_bytes)), kv_row_bytes=Slot.of(float(row_bytes)), memory_accesses=(MemoryAccessDeclaration("mla", "write", clamped * row_bytes, residency=Slot.of("cache")),)),
        ),
        sharding=op_contracts.OpShardingContract(dcp_row_shard=Slot.of(clamped), dcp_degree=Slot.of(cp), rank_owned_rows=Slot.of(clamped)),
    )


def emit_context_query_ready_logical(
    *, deps: tuple[str, ...], rows: int, query_rows: int, prefix: str, draft: DraftSpec, common: _OpContext,
) -> tuple[LogicalOpNode, str]:
    """Emit pure SSA query-embedding node after context writes, or a native barrier ``LogicalOpNode``."""
    del rows
    role = _logical_role(common["phase"])
    if int(query_rows) > 0:
        dt_code = parse_dtype_code(draft.activation_dtype)
        builder = LogicalGraphBuilder(
            layer_idx=common["layer"], role=role, stage=common["stage"], requests=common["requests"],
        )
        builder.native_vector(
            ((PortName("x"), builder.input("x", (query_rows, draft.hidden_size), dt_code)),),
            family=OpFamilyId("embedding"), output_dtype=Slot.of(dt_code),
            extra_deps=tuple(NodeId(d) for d in deps), name=prefix + "query_embedding",
        )
        (node,) = builder.emit_logical_nodes()
        fmt = Slot.of(op_enums.parse_numeric_format(draft.activation_dtype))
        emb = replace(
            node, data_deps=deps, control_deps=deps,
            ports=op_contracts.OpPortContract(control_edges=Slot.of(tuple(op_contracts.ControlEdgeRecord(NodeId(d)) for d in deps))),
            quant=op_contracts.OpQuantContract(input_format=fmt, output_format=fmt),
            execution=op_execution_contracts.OpExecutionContract(
                lowering=op_execution_contracts.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("embedding"))),
                token_work=op_execution_contracts.OpTokenWorkContract(embedding_role=Slot.of("draft_query")),
            ),
        )
        return emb, emb.op_id
    ready = LogicalOpNode(
        op_id=prefix + "context_query_ready", semantic_kind="barrier", layer_idx=common["layer"], role=role,
        logical_inputs=(), logical_outputs=(), data_deps=tuple(deps), control_deps=tuple(deps),
        quant_role="barrier", stage=common["stage"], requests=common["requests"],
    )
    return ready, ready.op_id


def prepare_logical(
    *, projection: LogicalOpNode, model: ModelSpec, draft: DraftSpec,
    rows: int, query_rows: int, prefix: str, stage: int, requests: tuple[str, ...],
    parallel: ParallelSpec | None = None, rows_by_view: Sequence[int] | None = None,
    views: Sequence[RequestView] | None = None, contexts: Sequence[int] | None = None,
    block: int = UNIT_CONTEXT_PARALLEL, use_prolog_v3: bool = True,
    layer_slot_valid_rows: Sequence[int | Sequence[int] | None] | None = None,
    requires_staging_scatter: bool | None = None,
    runtime: Software | None = None, machine: Hardware | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA external draft context-KV graph nodes and return ``(nodes, ready_op_id)``."""
    proj_mode = (draft.context_projection_mode or "none").strip()
    common: _OpContext = {"stage": stage, "layer": -1, "requests": requests, "phase": "draft"}
    if proj_mode == "shared_compressed_kv":
        node, ready_id = emit_context_query_ready_logical(
            deps=(projection.op_id,), rows=rows, query_rows=query_rows, prefix=prefix, draft=draft, common=common,
        )
        return (node,), ready_id
    if draft.attention_kind == "gqa" or proj_mode in {"fused_kv_bank", "per_layer_qkv"}:
        from mindie_agent.sim.prediction.frontend.draft_gqa_builders import (
            prepare_gqa_context_logical,
        )
        return prepare_gqa_context_logical(
            projection=projection, model=model, draft=draft, rows=rows, query_rows=query_rows,
            prefix=prefix, stage=stage, requests=requests, parallel=parallel,
            owned_scatter_rows_fn=owned_scatter_rows, rows_by_view=rows_by_view,
            views=views, contexts=contexts, block=block, layer_slot_valid_rows=layer_slot_valid_rows,
        )
    norm_id = projection.op_id
    kv_width = draft.kv_lora_rank + draft.qk_rope_head_dim
    row_bytes = kv_width * KV_ROW_BYTES_PER_ELEMENT
    rank_rows = owned_scatter_rows(rows, rows_by_view, views, contexts, parallel, block)
    staging_scatter = (
        bool(requires_staging_scatter) if requires_staging_scatter is not None
        else draft_cache_requires_prolog_v3_scatter(model, runtime=runtime, machine=machine, draft=draft, parallel=parallel)
    )
    prolog_dtype, is_mxfp8 = _dspark.resolve_prolog_dtypes(model, draft)
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp) if parallel is not None else UNIT_CONTEXT_PARALLEL
    emitted, stores = list[LogicalOpNode](), list[str]()
    act_code, act_fmt = parse_dtype_code(draft.activation_dtype), Slot.of(op_enums.parse_numeric_format(draft.activation_dtype))

    def _emit_vec(op_id: str, dep_id: str, elems: int, family: str, lyr: int) -> LogicalOpNode:
        b = LogicalGraphBuilder(layer_idx=lyr, role="draft", stage=stage, requests=requests)
        b.native_vector(((PortName("x"), b.input("x", (elems,), act_code)),), family=OpFamilyId(family), output_dtype=Slot.of(act_code), extra_deps=(NodeId(dep_id),), name=op_id)
        (v_n,) = b.emit_logical_nodes()
        return replace(v_n, data_deps=(dep_id,), ports=op_contracts.EMPTY_OP_PORT_CONTRACT, quant=op_contracts.OpQuantContract(input_format=act_fmt, output_format=act_fmt), execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(semantic_family=Slot.of(OpFamilyId(family)))))

    for layer in range(draft.layers):
        layer_valid = None
        if layer_slot_valid_rows is not None:
            layer_valid = layer_slot_valid_rows[layer] if layer < len(layer_slot_valid_rows) else None
            if layer_valid is None:
                continue
        layer_rank_rows = _layer_owned_rows(layer_valid, rows=rows, rank_rows=rank_rows, rows_by_view=rows_by_view, views=views, contexts=contexts, parallel=parallel, block=block)
        name, layer_common = prefix + f"context_kv{layer}", _OpContext(stage=stage, layer=layer, requests=requests, phase="draft")
        qkv_width = draft.q_lora_rank + kv_width
        if use_prolog_v3:
            quant_n = _dspark.build_prolog_quant_logical(name=name, norm_id=norm_id, draft=draft, rows=rows, prolog_dtype=prolog_dtype, layer_common=layer_common, source_port=_dspark.entry_output_port_logical(projection))
            if quant_n is not None:
                emitted.append(quant_n)
            prolog_n = _build_prolog_v3_logical(name=name, input_id=quant_n.op_id if quant_n is not None else norm_id, prolog_dtype=prolog_dtype, is_mxfp8=is_mxfp8, draft=draft, rows=rows, query_rows=query_rows, parallel=parallel, row_bytes=row_bytes, layer_rank_rows=layer_rank_rows, staging_scatter=staging_scatter, layer_common=layer_common)
            emitted.append(prolog_n)
            if not staging_scatter:
                stores.append(prolog_n.op_id)
                continue
            kv_ready = prolog_n.op_id
        else:
            act_dt, w_dt, out_dt, comp_dt, q_c, mm_exec = resolve_quant_matmul_contracts_logical(model.quant.value, "mla", rows, qkv_width, draft.hidden_size)
            b_mm = LogicalGraphBuilder(layer_idx=layer, role="draft", stage=stage, requests=requests)
            b_mm.matmul(b_mm.input("x", (rows, draft.hidden_size), act_dt, producer=NodeId(norm_id)), weight_shape=(qkv_width, draft.hidden_size), output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt), accum_dtype=q_c.accum_dtype.value_or(DTypeCode.FP32), name=name + ".qkv_a")
            (qkv_n,) = b_mm.emit_logical_nodes()
            qkv_n = replace(qkv_n, data_deps=(norm_id,), ports=op_contracts.EMPTY_OP_PORT_CONTRACT, quant=q_c, execution=mm_exec)
            norm_n = _emit_vec(name + ".kv_norm", qkv_n.op_id, rows * draft.kv_lora_rank, "rmsnorm", layer)
            emitted.extend((qkv_n, norm_n))
            kv_ready = norm_n.op_id
            if draft.qk_rope_head_dim:
                rope_n = _emit_vec(name + ".kv_rope", norm_n.op_id, rows * draft.qk_rope_head_dim, "rotary", layer)
                emitted.append(rope_n)
                kv_ready = rope_n.op_id
        stored = _build_kv_scatter_logical(prefix=name, source_id=kv_ready, rows=rows, layer_rank_rows=layer_rank_rows, kv_width=kv_width, row_bytes=row_bytes, dtype="bf16", cp=cp, layer_common=layer_common)
        emitted.append(stored)
        stores.append(stored.op_id)
    tail_node, ready_id = emit_context_query_ready_logical(
        deps=tuple(stores) or (norm_id,), rows=rows, query_rows=query_rows, prefix=prefix, draft=draft, common=common,
    )
    emitted.append(tail_node)
    return tuple(emitted), ready_id


def rewrite_mla_draft_body_prolog_logical(
    nodes: Sequence[LogicalOpNode], *, model: ModelSpec, runtime: Software, mode: str,
    machine: Hardware | None = None, target_model: ModelSpec | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Fuse dense RoPE MLA draft body preprocess SSA nodes into MlaPrologV3 plus power-of-2 head padding."""
    if mode not in _dspark.DRAFT_PHASES or not model.layer_plans:
        return tuple(nodes)
    layout_model = target_model if target_model is not None else model
    if not draft_cache_requires_prolog_v3(layout_model, runtime, machine):
        return tuple(nodes)
    eligible_plans = {plan.index: plan for plan in model.layer_plans if _dspark.is_prolog_eligible_mla_draft_layer(plan)}
    if not eligible_plans:
        return tuple(nodes)
    nodes_list = list(nodes)
    nodes_by_id, parallel = {node.op_id: node for node in nodes_list}, runtime.parallel
    cp = max(UNIT_CONTEXT_PARALLEL, parallel.cp)
    replacements: dict[str, tuple[LogicalOpNode, ...]] = {}
    removed_ids, redirects, attn_ready_deps = set[str](), dict[NodeId, NodeId](), dict[str, tuple[str, ...]]()
    for node in nodes_list:
        if node.semantic_kind != "attention" or node.layer_idx not in eligible_plans:
            continue
        plan = eligible_plans[node.layer_idx]
        entry_node, preprocess_ids = _dspark.collect_layer_preprocess_chain_logical(nodes_by_id, plan.index, node)
        if entry_node is None or not preprocess_ids:
            continue
        entry_shape, node_shape = node_primary_shape(entry_node), node_primary_shape(node)
        rows = entry_shape[0] if entry_shape else (node_shape[0] if node_shape else 0)
        if rows <= 0:
            continue
        layer_draft = _dspark.layer_draft_spec(model, plan)
        prolog_dtype, is_mxfp8 = _dspark.resolve_prolog_dtypes(model, layer_draft)
        kv_width = plan.kv_lora_rank + plan.qk_rope_head_dim
        row_bytes, layer_rank_rows = kv_width * KV_ROW_BYTES_PER_ELEMENT, owned_rows(rows, parallel)
        staging_scatter = draft_cache_requires_prolog_v3_scatter(layout_model, runtime=runtime, machine=machine, draft=layer_draft, parallel=parallel)
        layer_prefix = node.op_id.rsplit(".", 1)[0]
        layer_common: _OpContext = {"stage": node.stage, "layer": plan.index, "requests": node.requests, "phase": mode}
        emitted: list[LogicalOpNode] = []
        quant_n = _dspark.build_prolog_quant_logical(name=layer_prefix, norm_id=entry_node.op_id, draft=layer_draft, rows=rows, prolog_dtype=prolog_dtype, layer_common=layer_common, source_port=_dspark.entry_output_port_logical(entry_node))
        if quant_n is not None:
            emitted.append(quant_n)
        prolog_n = _build_prolog_v3_logical(name=layer_prefix, input_id=quant_n.op_id if quant_n is not None else entry_node.op_id, prolog_dtype=prolog_dtype, is_mxfp8=is_mxfp8, draft=layer_draft, rows=rows, query_rows=rows, parallel=parallel, row_bytes=row_bytes, layer_rank_rows=layer_rank_rows, staging_scatter=staging_scatter, layer_common=layer_common, publish_query_ports=True)
        emitted.append(prolog_n)
        kv_ready = prolog_n.op_id
        if staging_scatter:
            scatter_n = _build_kv_scatter_logical(prefix=layer_prefix, source_id=prolog_n.op_id, rows=rows, layer_rank_rows=layer_rank_rows, kv_width=kv_width, row_bytes=row_bytes, dtype=model.activation_dtype, cp=cp, layer_common=layer_common)
            emitted.append(scatter_n)
            kv_ready = scatter_n.op_id
        local_heads, _ = _resolve_prolog_heads_and_dims(layer_draft, parallel)
        prepared_heads = _prepared_prolog_heads(local_heads, prolog_dtype)
        q_nope_ready = q_rope_ready = prolog_n.op_id
        if prepared_heads > local_heads:
            head_nodes, q_nope_ready, q_rope_ready = _dspark.build_prolog_head_adjustment_logical(layer_prefix=layer_prefix, prolog_id=prolog_n.op_id, rows=rows, prepared_heads=prepared_heads, local_heads=local_heads, kv_lora_rank=plan.kv_lora_rank, qk_rope_head_dim=plan.qk_rope_head_dim, dtype=model.activation_dtype, staging_scatter=staging_scatter, layer_common=layer_common)
            emitted.extend(head_nodes)
        layer_redirects = _dspark.map_preprocess_redirects_logical(nodes_by_id=nodes_by_id, preprocess_ids=preprocess_ids, attn_node=node, prolog_id=prolog_n.op_id, q_nope_ready=q_nope_ready, q_rope_ready=q_rope_ready, kv_ready=kv_ready)
        replacements[node.op_id] = _dspark.preserve_preprocess_contracts_logical(nodes_by_id=nodes_by_id, preprocess_ids=preprocess_ids, entry_id=entry_node.op_id, emitted=emitted, redirects=layer_redirects)
        redirects.update(layer_redirects)
        attn_ready_deps[node.op_id] = (q_nope_ready, q_rope_ready, kv_ready)
        removed_ids.update(preprocess_ids)
    if not replacements:
        return tuple(nodes_list)
    return _dspark.apply_prolog_subgraph_rewrite_logical(nodes_list, removed_ids=removed_ids, replacements=replacements, redirects=redirects, attn_ready_deps=attn_ready_deps)
