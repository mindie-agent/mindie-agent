# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve logical paged-MLA caller declarations."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import mindie_agent.sim.prediction.frontend.mla_head_builders as mla_head_padding
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.context_parallel import (
    is_v41_replicated_cache_model,
    layer_dcp_degree,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    MlaParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import RequestShapeRecord, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    FP8_FORMATS,
    MAX_HEADS,
    PACKED_KERNEL,
    SFA_MAX_GENERIC_QUERY_GROUP_SIZE,
    SFA_PADDED_QUERY_GROUP_SIZE,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_query_gather_logical,
    emit_sfa_index_remap_logical,
)
from mindie_agent.sim.prediction.frontend.mla_attention_batches import _append_mla_attention
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    DEFAULT_INTERLEAVE,
    DEFAULT_QUERY_TILE,
)
from mindie_agent.sim.prediction.frontend.mla_cache_builders import (
    _apply_mla_dcp_prefill_kv_gather,
    _apply_mla_sparse_offload_and_selected,
    _produce_long_cache,
    _resolve_mla_index_inputs,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    native_fusion_active,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    LogicalAttentionResult,
    LogicalMlaBuilder,
    attach_dcp_query_wire_bytes_logical,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_builders import lower_index_path
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import _without_floating_index_scale
from mindie_agent.sim.prediction.frontend.mla_preprocess_builders import (
    _compressor_native_fusion_active,
    _select_mla_lowerings,
)
from mindie_agent.sim.prediction.frontend.mla_projection_builders import (
    _project_mla_inputs,
    _project_mla_output,
    emit_unabsorbed_kv_b_logical,
    enforce_pre_rope_latent_order_logical,
)
from mindie_agent.sim.prediction.frontend.mla_request_builders import _append_mla_request
from mindie_agent.sim.prediction.frontend.mla_view_preparation import (
    _is_unabsorbed_dense_prefill_view,
    _prepare_mla_views,
    _resolve_mla_dcp_flags,
    _resolve_mla_geometry,
)
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    apply_sparse_indexer_aux_stream_logical,
    apply_window_mla_kv_stream_logical,
    attach_control_predecessor_logical,
    build_unabsorbed_kv_b_input_logical,
    parse_bridge_phase,
    select_a5_bf16_window_sparse_mla_lowering,
)
from mindie_agent.sim.prediction.frontend.sparse_mla_builders import (
    bind_nope_a5_sparse_mla_logical,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    strip_legacy_port_shapes,
)
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.memory_traffic import require_machine_memory_hierarchy
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import FIA_ABI, FLASH_ABI
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from typing import NotRequired, TypedDict

    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.prediction.frontend.mla_preprocess_policy import MlaPrologAbiRegistry
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Case, Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    _CohortViews = Sequence[Sequence[RequestView]]

    class _MlaDefaultKernels(TypedDict):
        recipes: Collection[str]
        lowerings: dict[str, JsonValue]
        families: NotRequired[Collection[str]]


# Dense paged-MLA source domains. A5 binds FlashMla (aclnnFlashMla) for
# supported head counts; A2/A3 use the FIA page-tile kernel.
MAX_PAGED_MLA_HEADS = 64
FLASH_MLA_SUPPORTED_Q_HEADS = frozenset({8, 12, 64, 96})
PAGED_MLA_A5_PAGE_TILE = 128
ARCH22_PAGED_MLA_PAGE_TILE = 512
# The arch22 split-core tile rounds local heads to these power-of-two ceilings.
ARCH22_PAGED_MLA_HEAD_CEILINGS = frozenset({8, 16})
# Declared absorbed-MLA cache head geometry (latent, rope) of both families.
PAGED_MLA_HEAD_GEOMETRY = (512, 64)
PAGED_MLA_ARCH_FAMILIES = frozenset({"A2", "A3", "A5"})


# Source allocation maxima per owner for the reviewed no-mask/no-LSE kernels.
_PAGED_MLA_L1_BYTES = 516_096
_PAGED_MLA_L0_OPERAND_BYTES = 65_536
_ARCH22_PAGED_MLA_L0C_BYTES = 131_072
_ARCH22_PAGED_MLA_UB_BYTES = 174_080
_ARCH35_PAGED_MLA_L0C_BYTES = 262_144
_ARCH35_PAGED_MLA_UB_BYTES = 241_920
_ARCH22_PAGED_MLA_BUFFERS = {
    "l1": _PAGED_MLA_L1_BYTES,
    "l0a": _PAGED_MLA_L0_OPERAND_BYTES,
    "l0b": _PAGED_MLA_L0_OPERAND_BYTES,
    "l0c": _ARCH22_PAGED_MLA_L0C_BYTES,
    "ub": _ARCH22_PAGED_MLA_UB_BYTES,
}
_ARCH35_PAGED_MLA_BUFFERS = {
    **_ARCH22_PAGED_MLA_BUFFERS,
    "l0c": _ARCH35_PAGED_MLA_L0C_BYTES,
    "ub": _ARCH35_PAGED_MLA_UB_BYTES,
}
_PAIRED_PAGED_MLA_PIPES = (
    ("mte1", 1), ("mte2_aic", 1), ("fixpipe", 1),
    ("vector", 2), ("mte2_aiv", 2), ("mte3", 2),
)
INDEXED_ROPE_DIM = 64
INDEXED_VECTOR_BUFFER_BYTES = 189_952


def dense_mla_default(
    case: Case, phase: str, tokens: int, dense_mla: Iterable[LayerPlan], *,
    kernels: _MlaDefaultKernels, pipes: bool, parallel: ParallelSpec,
) -> dict[str, str]:
    recipes, lowerings = kernels["recipes"], kernels["lowerings"]
    explicit = ("attention" in kernels.get("families", {}) or "mla_attention" in recipes
                or any(k in lowerings for k in ("paged_mla_attention", "mla_decode")))
    arch_family = case.machine.arch_family
    is_a5 = arch_family == "A5"
    valid_heads: Callable[[int], bool] = ((lambda h: 1 <= h <= MAX_PAGED_MLA_HEADS)
                   if is_a5 else (lambda h: h > 0 and (1 << (h - 1).bit_length())
                                  in ARCH22_PAGED_MLA_HEAD_CEILINGS))
    page_tile = PAGED_MLA_A5_PAGE_TILE if is_a5 else ARCH22_PAGED_MLA_PAGE_TILE
    req_buffers = _ARCH35_PAGED_MLA_BUFFERS if is_a5 else _ARCH22_PAGED_MLA_BUFFERS
    paired_pipes = all(
        all(next((size for name, size in reversed(die.buffers) if name == pool), 0) >= needed
            for pool, needed in req_buffers.items())
        and all(die.units(role) == die.compute_units * ratio for role, ratio in _PAIRED_PAGED_MLA_PIPES)
        for die in case.machine.dies
    )
    reason = ("explicit_implementation_preserved" if explicit else
              "partitioned_attention_domain" if phase != "decode" and parallel.pcp != 1 else
              "decode_profile_only" if phase != "decode" else
              "independent_copy_pipes_not_declared" if not (pipes and paired_pipes) else
              "partitioned_attention_domain" if parallel.cp != 1 else
              "paged_mla_source_geometry_outside_reviewed_domain" if (
                  arch_family not in PAGED_MLA_ARCH_FAMILIES
                  or tokens != 1 or case.model.activation_dtype != "bf16"
                  or case.model.quant.value.kv_dtype != "bf16"
                  or case.runtime.kv_block_size < 1 or page_tile % case.runtime.kv_block_size != 0
                  or any(p.window or p.noncausal_attention
                         or (p.kv_lora_rank, p.qk_rope_head_dim) != PAGED_MLA_HEAD_GEOMETRY
                         or not valid_heads(p.num_heads // max(parallel.tp, 1))
                         for p in dense_mla)) else "")
    if not reason:
        domain: JsonObject = {"phases": ["decode"], "max_query_tokens": {"min": 1, "max": 1}, "sequences": {"min": 1}}
        if is_a5:
            binding: JsonObject = {"implementation": "ascend_paged_mla_decode_arch35",
                       "options": {"dispatch": "source_split_core_v2"}}
        else:
            domain["min_context_tokens"] = {"min": ARCH22_PAGED_MLA_PAGE_TILE}
            binding = {"implementation": "ascend_paged_mla_decode_arch22",
                       "options": {"dispatch": "source_split_core_v2"}}
        lowerings["paged_mla_attention"] = {
            "cases": [{"domain": domain, "binding": binding}],
            "otherwise": "analytical",
        }
    a5_flash_eligible = bool(
        is_a5 and parallel.pcp == 1
        and case.model.activation_dtype in {"bf16", "fp16"}
        and case.model.quant.value.kv_dtype in {"bf16", "fp16"}
        and all(
            not p.window and not p.noncausal_attention
            and (p.kv_lora_rank, p.qk_rope_head_dim) == PAGED_MLA_HEAD_GEOMETRY
            and (p.num_heads // max(parallel.tp, 1)) in FLASH_MLA_SUPPORTED_Q_HEADS
            and ((p.num_heads // max(parallel.tp, 1)) * max(parallel.cp, 1)) in FLASH_MLA_SUPPORTED_Q_HEADS
            for p in dense_mla
        )
    )
    return {"family": "paged_mla_decode",
            "selection": "preserved" if reason else "default_installed",
            "reason": reason or "supported_tensor_and_resource_geometry",
            **({"abi": FLASH_ABI, "native_kind": "FlashMla"}
               if (is_a5 and (not reason or a5_flash_eligible))
               else ({"abi": FIA_ABI, "native_kind": "FusedInferAttentionScore"}
                     if not reason else {}))}


def reorder_fused_index_slices_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str,
) -> tuple[LogicalOpNode, ...]:
    """Order ``index_k``/``index_norm`` slice before ``index_weights`` slice off ``k_weights_proj``."""
    if (not any(node.op_id == f"{prefix}.k_weights_proj" for node in nodes)
            or any(node.stream for node in nodes if node.op_id.startswith(f"{prefix}.index_"))):
        return tuple(nodes)
    weights_id, key_id, norm_id = f"{prefix}.index_weights", f"{prefix}.index_k", f"{prefix}.index_norm"
    ordered = list(nodes)
    weights_idx = next((i for i, node in enumerate(ordered) if node.op_id == weights_id), None)
    norm_idx = next((i for i, node in enumerate(ordered) if node.op_id == norm_id), None)
    if weights_idx is None or norm_idx is None:
        return tuple(nodes)
    if weights_idx < norm_idx:
        moved_ids = {weights_id}
        for node in ordered[weights_idx + 1 : norm_idx + 1]:
            if any(dep in moved_ids for dep in node.data_deps):
                moved_ids.add(node.op_id)
        if key_id in moved_ids or norm_id in moved_ids:
            return tuple(nodes)
        kept = [node for node in ordered if node.op_id not in moved_ids]
        insert_at = next(i for i, node in enumerate(kept) if node.op_id == norm_id) + 1
        ordered = kept[:insert_at] + [node for node in ordered if node.op_id in moved_ids] + kept[insert_at:]
        weights_idx = next(i for i, node in enumerate(ordered) if node.op_id == weights_id)
    ordered[weights_idx] = attach_control_predecessor_logical(ordered[weights_idx], norm_id)
    return tuple(ordered)


def finalize_mla_layer_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, mode: str,
    parallel: ParallelSpec, is_v41: bool, layer_dcp: int, runtime: Software | None,
) -> tuple[LogicalOpNode, ...]:
    """Run window KV stream, sparse indexer aux stream, and fused index slice ordering in SSA."""
    result = apply_window_mla_kv_stream_logical(
        nodes, prefix=prefix, plan=plan, mode=mode, parallel=parallel, is_v41=is_v41, runtime=runtime,
    )
    result = apply_sparse_indexer_aux_stream_logical(
        result, prefix=prefix, plan=plan, mode=mode, layer_dcp=layer_dcp, runtime=runtime,
    )
    return reorder_fused_index_slices_logical(result, prefix=prefix)


def _memory_hierarchy(
    machine: Hardware | None, *, hierarchy: MemoryHierarchySpec | None = None,
) -> MemoryHierarchySpec:
    """Declared device hierarchy for traffic planning; fails closed when absent."""
    return require_machine_memory_hierarchy(machine, hierarchy=hierarchy)


def _mla_idle_dcp_owner_logical(
    *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, mode: str, runtime: Software | None,
    policy: AttentionPolicy | None, machine: Hardware | None, cp_interleave_size: int,
    cohort_dec_views: tuple[RequestView, ...], peer_dec_rows: tuple[int, ...],
    local_dp_pos: int, pcp_factor: int, tp_gather: int, dp_width: int,
    physical_rank: int | None = None, explicit_physical_rank: bool = False,
    hierarchy: MemoryHierarchySpec | None = None,
) -> LogicalAttentionResult:
    """Idle KV-owner peer in a cross-DP DCP cohort: gather Q, run attention, return partial O/LSE."""
    b = LogicalMlaBuilder(prefix, plan, stage, cohort_dec_views, model, mode)
    hierarchy = _memory_hierarchy(machine, hierarchy=hierarchy)
    b.effective_l2_bytes = hierarchy.effective_l2_bytes
    heads = plan.num_heads // parallel.tp
    width = plan.qk_nope_head_dim + plan.qk_rope_head_dim
    latent = plan.mla_variant != "latent_mqa"
    latent_dim = plan.kv_lora_rank if latent else plan.head_dim
    qk_dim = latent_dim + plan.qk_rope_head_dim if latent else width
    gather_w = (plan.kv_lora_rank + plan.qk_rope_head_dim) if latent else width
    query_tile = policy.query_tile if policy else DEFAULT_QUERY_TILE
    is_sparse = bool(plan.indexer or plan.owns_topk
                     or plan.topk_owner_layer_id >= 0
                     or plan.index_k_owner_layer_id >= 0)
    requests = b.placement["requests"]
    gather_nodes, q_dcp, dcp_heads, _ = emit_dcp_query_gather_logical(
        prefix=prefix, stage=stage, layer=plan.index,
        requests=requests, mode=mode, deps=(deps,),
        rows=0, local_heads=heads, head_width=gather_w,
        act_dtype=model.activation_dtype, tp_gather=tp_gather,
        dp_width=dp_width, pack_inputs=False, q_replicate=False,
        peer_rows=peer_dec_rows, local_dp_pos=local_dp_pos,
        pcp_factor=pcp_factor,
    )
    b.extend(attach_dcp_query_wire_bytes_logical(
        gather_nodes, rows=0, local_heads=heads, eff_heads=dcp_heads,
        head_width=gather_w, act_dtype=model.activation_dtype, tp_gather=tp_gather,
        dp_width=dp_width, peer_rows=peer_dec_rows,
    ))
    outputs: list[str] = []
    request_op = partial(
        _append_mla_request, b=b, runtime=runtime, parallel=parallel, quant=quant,
        local_heads=heads, dcp_heads=dcp_heads, dp_width=dp_width,
        qk_dim=qk_dim, latent_dim=latent_dim, latent=latent,
        query_tile=query_tile, hierarchy=hierarchy, topk=None,
        q_local=q_dcp, rotary_local=q_dcp, q_dcp=q_dcp, rotary_dcp=q_dcp,
        store=None, long_store=None, metadata_ready=None,
        machine=machine, head_contract=None, offload_info=None)
    _append_mla_attention(
        b, outputs, (), runtime, None, parallel, False, model, plan, quant,
        query_tile, cp_interleave_size, None, heads, dcp_heads, latent_dim, qk_dim,
        False, request_op, None, False, False,
        is_sparse, pcp_factor, tp_gather, dp_width, policy, heads, 0,
        hierarchy, stage, mode, q_dcp, None,
        cohort_decode_views=cohort_dec_views,
        peer_decode_rows=peer_dec_rows,
        local_dp_pos=local_dp_pos,
        idle_dcp_owner=True,
        physical_rank=physical_rank,
        explicit_dp_cohort=True,
        explicit_physical_rank=explicit_physical_rank)
    return LogicalAttentionResult(nodes=tuple(b.nodes), last=outputs[-1])


def _finalize_mla_index_and_head_inputs(
    b: LogicalMlaBuilder, *, prefix: str, stage: int, mode: str, plan: LayerPlan, q: int,
    valid: int, cp: int, decode_dcp: bool, sharded_indexer: bool, cp_interleave_size: int,
    compressed_latent: str | None, topk: str | None, logical_heads: int, padded_heads: int,
    q_local: str, rotary_local: str, q_dcp: str, rotary_dcp: str,
    head_contract: mla_head_padding.HeadPadding | None,
) -> tuple[str | None, str, str, str, str]:
    b.nodes[:] = enforce_pre_rope_latent_order_logical(
        b.nodes, prefix=b.prefix, compressed_latent=compressed_latent,
    )
    attn_topk = topk
    if decode_dcp and topk and not sharded_indexer and plan.index_topk > 0:
        requests = b.placement["requests"]
        attn_topk = b.add(emit_sfa_index_remap_logical(
            prefix=prefix, stage=stage, layer=plan.index,
            requests=requests, mode=mode, topk_dep=topk,
            rows=max(1, valid), topk=plan.index_topk,
            layer_dcp=cp, interleave=cp_interleave_size,
        ))
    if head_contract is not None and logical_heads != padded_heads:
        pad_nodes, padded_inputs = mla_head_padding.query_inputs_logical(
            prefix=b.prefix, layer=b.common["layer"], stage=b.common["stage"],
            requests=b.common["requests"], phase=b.common["phase"],
            activation_dtype=b.model.activation_dtype, declaration=head_contract,
            tokens=q, query=q_local, rotary=rotary_local, plan=plan,
        )
        b.extend(pad_nodes)
        q_local, rotary_local = padded_inputs
        if not decode_dcp:
            q_dcp, rotary_dcp = q_local, rotary_local
    return attn_topk, q_local, rotary_local, q_dcp, rotary_dcp


def mla_logical(
    *, prefix: str, plan: LayerPlan, views: tuple[RequestView, ...], stage: int, deps: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, mode: str, padded_tokens: int,
    cache_ids: Mapping[int, str], topk_ids: Mapping[int, str],
    index_cache_ids: Mapping[int, str], candidate_ids: Mapping[int, str],
    stage_of: Callable[[int], int], cp_interleave_size: int = DEFAULT_INTERLEAVE,
    runtime: Software | None = None, policy: AttentionPolicy | None = None,
    machine: Hardware | None = None, hierarchy: MemoryHierarchySpec | None = None,
    reuse_index_selection: bool = False, shared_topk: Mapping[int, str] | None = None,
    dcp_cohort_views_by_member: _CohortViews | None = None, dcp_local_pos: int = 0,
    physical_rank: int | None = None, explicit_physical_rank: bool = False,
    abi_registry: MlaPrologAbiRegistry | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> LogicalAttentionResult:
    """[Cohesive-Pipeline] Lower one MLA layer natively to pure SSA ``LogicalOpNode``s."""
    prepared_views: tuple[
        tuple[RequestView, ...], int, int, int, tuple[RequestView, ...], tuple[int, ...], int,
    ] = _prepare_mla_views(
        plan, model, runtime, mode, parallel, views,
        dcp_cohort_views_by_member, dcp_local_pos)
    views, pcp_factor, tp_gather, dp_width, cohort_dec_views, peer_dec_rows, local_dp_pos = prepared_views
    if (padded_tokens == 0 and not views and layer_dcp_degree(plan, parallel) > 1
            and dp_width > 1 and cohort_dec_views):
        return _mla_idle_dcp_owner_logical(
            prefix=prefix, plan=plan, stage=stage, deps=deps, model=model,
            parallel=parallel, quant=quant, mode=mode, runtime=runtime,
            policy=policy, machine=machine, cp_interleave_size=cp_interleave_size,
            cohort_dec_views=cohort_dec_views, peer_dec_rows=peer_dec_rows,
            local_dp_pos=local_dp_pos, pcp_factor=pcp_factor,
            tp_gather=tp_gather, dp_width=dp_width,
            physical_rank=physical_rank,
            explicit_physical_rank=explicit_physical_rank, hierarchy=hierarchy)
    quant = _without_floating_index_scale(quant)
    if model.quant.present:
        model_quant = _without_floating_index_scale(model.quant.value)
        if model_quant is not model.quant.value:
            model = replace(model, quant=Slot.of(model_quant))
    b = LogicalMlaBuilder(prefix, plan, stage, views, model, mode)
    hierarchy = _memory_hierarchy(machine, hierarchy=hierarchy)
    b.effective_l2_bytes = hierarchy.effective_l2_bytes
    dcp_flags: tuple[int, bool, bool, bool, bool, int, bool, bool, bool, int, int] = _resolve_mla_dcp_flags(
        plan=plan, model=model, parallel=parallel, views=views, runtime=runtime,
        cp_interleave_size=cp_interleave_size, pcp_factor=pcp_factor,
        dp_width=dp_width, cohort_dec_views=cohort_dec_views,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member)
    (layer_dcp, is_sparse, sharded_indexer, has_prefill,
     sfa_replicated_prefill_path, cp, decode_dcp, paired_sfa_mode,
     q_replicate, own_block, index_rope) = dcp_flags
    eff_dcp_only = max(1, tp_gather * dp_width)
    lowerings: tuple[Selection | None, Selection | None, Selection | None, Selection | None, Selection | None] = _select_mla_lowerings(
        runtime, plan, parallel, model, quant, views, padded_tokens, machine,
        eff_dcp=eff_dcp_only, is_sparse=is_sparse,
        cp_interleave_size=cp_interleave_size, sharded_indexer=sharded_indexer,
        abi_registry=abi_registry)
    prolog, partial_rotary, paged, selected, mixed_quant = lowerings
    arch = _resolve_arch(runtime, machine)
    native_cache_epilogs = native_fusion_active(runtime, machine)
    if mixed_quant is None and selected is None and not _attention_caller_pinned(runtime):
        mixed_quant = select_a5_bf16_window_sparse_mla_lowering(
            runtime=runtime, plan=plan, parallel=parallel, model=model,
            views=views, padded_tokens=padded_tokens, machine=machine,
            arch=arch, native_fusion=native_cache_epilogs,
        )
    q, h = padded_tokens, model.hidden_size
    geometry = _resolve_mla_geometry(
        plan=plan, model=model, parallel=parallel, views=views, runtime=runtime,
        policy=policy, machine=machine, is_sparse=is_sparse, layer_dcp=layer_dcp,
        pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
        local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member,
        explicit_physical_rank=explicit_physical_rank,
        selected=selected, prolog=prolog)
    (heads, logical_heads, head_contract, dsa_prefill, width, latent,
     query_tile, kv_width, has_unabsorbed_prefill, all_unabsorbed_prefill,
     store_dcp_ranks, latent_dim, qk_dim) = geometry
    do_rope = bool(plan.mla_do_rope)
    native_fusion = _compressor_native_fusion_active(
        runtime, machine, shipping_available=shipping_available)
    is_v41 = is_v41_replicated_cache_model(model)
    (q_local, q_unabsorbed, rotary_local, q_dcp, rotary_dcp, q_norm, valid, pcp_prefill,
     store, dcp_heads, cache_hidden, cache_views, cache_q, v4_hidden_gathered,
     kpool_gathered, kv_norm_id, kv_b_heads) = _project_mla_inputs(
        b, q, h, heads, width, kv_width, deps, prolog, do_rope, partial_rotary, views,
        parallel, own_block, native_cache_epilogs, latent, quant,
        decode_dcp=decode_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather,
        dp_width=dp_width, q_replicate=q_replicate, is_sparse=is_sparse,
        peer_rows=(peer_dec_rows if (dp_width > 1 and decode_dcp) else None),
        local_dp_pos=local_dp_pos, runtime=runtime, is_v41=is_v41, machine=machine,
        layer_dcp=layer_dcp, store_rank_candidates=store_dcp_ranks,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
        all_unabsorbed_prefill=all_unabsorbed_prefill)
    long_cache: tuple[str | None, str | None] = _produce_long_cache(
        b, store, stage_of, cache_views, cache_hidden,
        sum((v.q_len for v in cache_views), 0), cache_q,
        native_fusion, parallel, own_block,
        native_cache_epilogs, pcp_prefill and not v4_hidden_gathered, cache_ids, cp,
        runtime=runtime, is_v41=is_v41, layer_dcp=layer_dcp,
        store_rank_candidates=store_dcp_ranks, arch=_resolve_arch(runtime, machine),
        shipping_available=shipping_available)
    long_store, compressed_latent = long_cache
    gathered_cache: tuple[str | None, str | None] = _apply_mla_dcp_prefill_kv_gather(
        b, prefix=prefix, stage=stage, plan=plan, model=model, views=views, mode=mode,
        store=store, long_store=long_store,
        sfa_replicated_prefill_path=sfa_replicated_prefill_path,
        is_sparse=is_sparse, layer_dcp=layer_dcp, has_prefill=has_prefill,
        cp_interleave_size=cp_interleave_size,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member)
    store, long_store = gathered_cache
    unabs_views = (
        tuple(v for v in views if _is_unabsorbed_dense_prefill_view(v) and int(v.q_len) > 0)
        if has_unabsorbed_prefill else ()
    )
    unabs_kv_b_rows = sum(int(v.kv_len) for v in unabs_views)
    kv_b_dep = None
    if unabs_kv_b_rows:
        kv_b_in_nodes, kv_b_input = build_unabsorbed_kv_b_input_logical(
            prefix=prefix, stage=b.common["stage"], layer=b.common["layer"],
            requests=b.common["requests"], phase=parse_bridge_phase(b.common["phase"]),
            kv_norm=kv_norm_id, store=store, rows=unabs_kv_b_rows, norm_rows=cache_q,
            kv_lora_rank=plan.kv_lora_rank, dtype=model.activation_dtype,
            cache_read=pcp_prefill or any(view.context > 0 for view in unabs_views),
        )
        b.extend(kv_b_in_nodes)
        kv_b_nodes = emit_unabsorbed_kv_b_logical(
            prefix=prefix, stage=b.common["stage"], layer=b.common["layer"],
            requests=b.common["requests"], phase=b.common["phase"],
            kv_deps=(kv_b_input,), rows=unabs_kv_b_rows, heads=kv_b_heads, plan=plan, model=model,
        )
        b.extend(kv_b_nodes)
        kv_b_dep = kv_b_nodes[-1].op_id
    index_inputs: tuple[Selection | None, bool, str | None, tuple[RequestView, ...] | None, int | None] = _resolve_mla_index_inputs(
        runtime=runtime, plan=plan, is_v41=is_v41, pcp_prefill=pcp_prefill,
        kpool_gathered=kpool_gathered, v4_hidden_gathered=v4_hidden_gathered,
        cache_hidden=cache_hidden, cache_views=cache_views, cache_q=cache_q,
        views=views, parallel=parallel, q=q)
    pool_binding, v41_comp_gathered, idx_hidden, idx_views, idx_q = index_inputs
    index_outputs: tuple[str | None, str | None, str | None, str | None] = lower_index_path(
        b, plan=plan, model=model, quant=quant, parallel=parallel, views=views,
        deps=deps, runtime=runtime, padded_tokens=q, valid=valid, cp=cp,
        own_block=own_block, long_store=long_store,
        compressed_latent=compressed_latent, cache_ids=cache_ids,
        index_cache_ids=index_cache_ids, candidate_ids=candidate_ids,
        topk_ids=topk_ids, q_norm=q_norm, stage=stage, stage_of=stage_of,
        index_rope=index_rope, pool_binding=pool_binding,
        pcp_prefill=pcp_prefill, dsa_prefill=dsa_prefill, hierarchy=hierarchy,
        reuse_selection=reuse_index_selection, shared_topk=shared_topk,
        fused_compressor=native_fusion,
        cache_hidden_dep=idx_hidden,
        cache_views=idx_views,
        cache_padded_tokens=idx_q,
        skip_pcp_index_gather=(v4_hidden_gathered or kpool_gathered is not None
                               or v41_comp_gathered),
        machine=machine, store_rank_candidates=store_dcp_ranks,
        physical_rank=physical_rank, shipping_available=shipping_available)
    index_store, topk, candidate, _ = index_outputs
    attn_topk, q_local, rotary_local, q_dcp, rotary_dcp = _finalize_mla_index_and_head_inputs(
        b, prefix=prefix, stage=stage, mode=mode, plan=plan, q=q, valid=valid,
        cp=cp, decode_dcp=decode_dcp, sharded_indexer=sharded_indexer,
        cp_interleave_size=cp_interleave_size, compressed_latent=compressed_latent,
        topk=topk, logical_heads=logical_heads, padded_heads=heads if head_contract else logical_heads,
        q_local=q_local,
        rotary_local=rotary_local, q_dcp=q_dcp, rotary_dcp=rotary_dcp, head_contract=head_contract)
    selected_outputs: tuple[
        str | None, str | None, str | None, JsonObject | None, str | None, list[str],
    ] = (
        _apply_mla_sparse_offload_and_selected(
            b, prefix=prefix, stage=stage, mode=mode, plan=plan, model=model,
            runtime=runtime, parallel=parallel, quant=quant, views=views,
            deps=deps, store=store, long_store=long_store, attn_topk=attn_topk,
            q=q, stage_of=stage_of, heads=heads, dcp_heads=dcp_heads,
            logical_heads=logical_heads, latent_dim=latent_dim,
            decode_dcp=decode_dcp, paired_sfa_mode=paired_sfa_mode,
            pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
            cohort_dec_views=cohort_dec_views, peer_dec_rows=peer_dec_rows,
            local_dp_pos=local_dp_pos, q_local=q_local, rotary_local=rotary_local,
            q_dcp=q_dcp, rotary_dcp=rotary_dcp, head_contract=head_contract,
            selected=selected, paged=paged, mixed_quant=mixed_quant, machine=machine,
            physical_rank=physical_rank)
    )
    store, long_store, attn_topk, offload_info, metadata_ready, outputs = selected_outputs
    eff_paired_sfa_mode = False if (offload_info and offload_info.get("fused_sfa_recipe")) else paired_sfa_mode
    request_op = partial(
        _append_mla_request, b=b, runtime=runtime, parallel=parallel, quant=quant,
        local_heads=heads, dcp_heads=dcp_heads, dp_width=dp_width,
        qk_dim=qk_dim, latent_dim=latent_dim, unabsorbed_qk_dim=width,
        unabsorbed_v_dim=plan.v_head_dim, latent=latent, query_tile=query_tile,
        hierarchy=hierarchy, topk=attn_topk, q_local=q_local, q_unabsorbed=q_unabsorbed,
        rotary_local=rotary_local, q_dcp=q_dcp, rotary_dcp=rotary_dcp,
        store=store, long_store=long_store, metadata_ready=metadata_ready,
        machine=machine, head_contract=head_contract, offload_info=offload_info,
        kv_b_dep=kv_b_dep, interleave=cp_interleave_size)
    unabsorbed_outputs = _append_mla_attention(
        b, outputs, views, runtime, selected, parallel, dsa_prefill, model, plan, quant,
        query_tile, cp_interleave_size, attn_topk, heads, dcp_heads, latent_dim, qk_dim,
        reuse_index_selection, request_op, mixed_quant, pcp_prefill, eff_paired_sfa_mode,
        is_sparse, pcp_factor, tp_gather, dp_width, policy, logical_heads, q,
        hierarchy, stage, mode, q_local, store,
        cohort_decode_views=(cohort_dec_views if dp_width > 1 else None),
        peer_decode_rows=(peer_dec_rows if dp_width > 1 else None),
        local_dp_pos=local_dp_pos, sharded_indexer=sharded_indexer,
        physical_rank=physical_rank,
        explicit_dp_cohort=(dcp_cohort_views_by_member is not None),
        explicit_physical_rank=bool(explicit_physical_rank),
        sfa_replicated_prefill_path=sfa_replicated_prefill_path,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
        unabsorbed_qk_dim=width, unabsorbed_v_dim=plan.v_head_dim)
    last = _project_mla_output(
        b, logical_heads, latent, outputs, q, plan, head_contract, deps, h, partial_rotary,
        parallel, model, dsa_prefill, views=views, runtime=runtime,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
        unabsorbed_outputs=tuple(unabsorbed_outputs))
    b.nodes[:] = _bind_a5_sparse_attention_routes_logical(
        b.nodes, outputs, model=model, plan=plan, views=views,
        runtime=runtime, arch=arch, native_fusion=native_cache_epilogs,
    )
    cache_store = long_store or store
    finalized_nodes = finalize_mla_layer_logical(
        b.nodes, prefix=prefix, plan=plan, mode=mode,
        parallel=parallel, is_v41=is_v41, layer_dcp=layer_dcp, runtime=runtime,
    )
    return LogicalAttentionResult(
        nodes=finalized_nodes, last=last,
        cache_store_id=Slot.of(cache_store) if cache_store is not None else EMPTY_SLOT,
        index_store_id=Slot.of(index_store) if index_store is not None else EMPTY_SLOT,
        topk_id=Slot.of(topk) if topk is not None else EMPTY_SLOT,
        candidate_id=Slot.of(candidate) if candidate is not None else EMPTY_SLOT,
    )


_A5_FLOAT_KV_DTYPES = frozenset({"bf16", "fp16"})


def _attention_caller_pinned(runtime: Software | None) -> bool:
    return (
        is_caller_pinned_binding(runtime, "families", "attention")
        or any(
            is_caller_pinned_binding(runtime, "recipes", recipe)
            for recipe in ("latent_attention0", "latent_attention_batch")
        )
    )


def _bind_a5_fp8_qsfa_node_logical(
    node: LogicalOpNode, *, model: ModelSpec, plan: LayerPlan, cache_dtype: str,
    rows: int, heads: int, topk: int, sequences: tuple[SequenceLengthPair, ...],
    request_shapes: tuple[RequestShapeRecord, ...],
) -> LogicalOpNode:
    """Bind A5 RoPE+FP8-KV dense sparse MLA to ``KvQuantSparseFlashAttentionVllm``."""
    cp_deg = max(1, node.sharding.cp.value_or(1))
    query_tokens = sum(pair.query for pair in sequences) or rows
    act_code = parse_dtype_code(model.activation_dtype)
    kv_code = parse_dtype_code(cache_dtype)
    qk_dim = plan.kv_lora_rank + plan.qk_rope_head_dim
    index_geom = AttentionIndexGeometry(
        query_rows=Slot.of(query_tokens), logical_heads=Slot.of(heads),
        physical_heads=Slot.of(heads), head_dim=Slot.of(plan.kv_lora_rank),
        context_partitions=Slot.of(cp_deg), top_k=Slot.of(topk),
        kv_lengths=tuple(pair.context for pair in sequences),
    )
    native_contract = Slot.of(NativeAttentionContract(
        abi=SymbolName(PACKED_KERNEL),
        geometry=AttentionKernelSpec(
            variant="mla_decode" if node.role in {"decode", "draft"} else "paged_mla",
            phase="prefill" if node.role == "prefill" else "decode",
            query_tokens=query_tokens, num_q_heads=heads,
            head_dim=qk_dim, v_head_dim=plan.kv_lora_rank,
            sequences=tuple((pair.query, pair.context) for pair in sequences),
            batch_size=max(1, len(sequences)), return_lse=True,
            kv_dtype=kv_code, query_dtype=act_code, output_dtype=act_code, fa_quant_mode="fp8",
            mla=Slot.of(MlaParams(
                plan.kv_lora_rank, q_lora_rank=plan.q_lora_rank,
                qk_nope_head_dim=plan.qk_nope_head_dim, qk_rope_head_dim=plan.qk_rope_head_dim,
                v_head_dim=plan.kv_lora_rank, head_padding_to=heads,
            )),
            paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(topk))),
            cp=Slot.of(ContextParallelParams(
                pcp_degree=1, dcp_degree=cp_deg, cp_rank=0,
                cp_mode="dcp_gather" if cp_deg > 1 else "none",
            )),
        ),
    ))
    out_shape = (query_tokens, heads, plan.kv_lora_rank)
    out_tensor = TensorGeometry(PortName("output"), Slot.of(act_code), Slot.of(out_shape))
    attention = node.execution.attention
    if attention.attention_tensor_view.present:
        attention = replace(
            attention,
            attention_tensor_view=Slot.of(replace(
                attention.attention_tensor_view.value, output=Slot.of(out_tensor),
            )),
        )
    ssa = LogicalGraphBuilder(
        layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    q_val = ssa.input("q", out_shape, act_code)
    ssa.attention(
        q_val, kind="mla", v_head_dim=plan.kv_lora_rank, output_dtype=Slot.of(act_code),
        attention_contract=native_contract, name=node.op_id,
        stream=node.stream, capture=node.capture,
    )
    (emitted,) = ssa.emit_logical_nodes()
    return replace(
        emitted, semantic_kind=node.semantic_kind,
        data_deps=node.data_deps, control_deps=node.control_deps,
        input_producers=node.input_producers, quant=node.quant,
        sharding=node.sharding, semantics=node.semantics,
        provenance=node.provenance, source_boundary="kernel",
        ports=replace(
            strip_legacy_port_shapes(node.ports),
            request_shapes=request_shapes, tensor_outputs=(out_tensor,),
        ),
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering,
                program_kind=Slot.of(op_enums.parse_program_kind("indexed_attention")),
                kernel=Slot.of(SymbolName(PACKED_KERNEL)),
                native_kind=Slot.of(SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)),
            ),
            attention=replace(
                attention,
                indexed_attention_geometry=Slot.of(index_geom),
                attention_contract=native_contract,
            ),
        ),
    )


def _bind_a5_float_sfa_prefill_node_logical(
    node: LogicalOpNode, *, plan: LayerPlan, rows: int, heads: int,
    sequences: tuple[SequenceLengthPair, ...], request_shapes: tuple[RequestShapeRecord, ...],
) -> LogicalOpNode:
    """Bind A5 BF16/FP16 dense sparse MLA prefill to ``SparseFlashAttentionVllm``."""
    float_caller = cann_symbols.SparseFlashAttentionVllm
    query_tokens = sum(seq.query for seq in sequences) or rows
    out_shape = (query_tokens, heads, plan.kv_lora_rank)
    out_layout = TensorLayoutDeclaration(
        shape=Slot.of(out_shape),
        storage_shape=Slot.of((max(rows, query_tokens), heads, plan.kv_lora_rank)),
    )
    out_geom = TensorGeometry(
        PortName("output"), Slot.of(node_primary_dtype(node)), Slot.of(out_shape),
        layout=Slot.of(out_layout),
    )
    kernels = node.execution.kernels.value_or(KernelExecutionDeclarations())
    return replace(
        node,
        ports=replace(
            node.ports, request_shapes=request_shapes,
            tensor_outputs=node.ports.tensor_outputs or (out_geom,),
            output_layout=node.ports.output_layout if node.ports.output_layout.present else Slot.of(out_layout),
        ),
        execution=replace(
            node.execution,
            lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName(float_caller))),
            kernels=Slot.of(replace(kernels, paired_float_sfa=Slot.of(True))),
        ),
    )


def _bind_a5_sparse_attention_routes_logical(
    nodes: Sequence[LogicalOpNode], outputs: Sequence[str], *, model: ModelSpec, plan: LayerPlan,
    views: Sequence[RequestView], runtime: Software | None, arch: str, native_fusion: bool,
) -> tuple[LogicalOpNode, ...]:
    """Close A5 dense sparse-MLA frontend routing gaps purely from structural traits."""
    is_sparse_layer = bool(
        plan.indexer or plan.owns_topk
        or plan.topk_owner_layer_id >= 0
        or plan.index_k_owner_layer_id >= 0
    )
    if (
        not native_fusion or arch != "A5" or _attention_caller_pinned(runtime)
        or plan.cache_kind != "dense" or plan.mla_variant != "latent_mla"
        or not is_sparse_layer or int(plan.index_topk) <= 0
        or plan.noncausal_attention or plan.window
        or str(model.activation_dtype).strip().lower() != "bf16"
    ):
        return tuple(nodes)
    by_request, output_ids = {view.request_id: view for view in views}, set(outputs)
    updated = list(nodes)
    insertions: list[tuple[int, LogicalOpNode]] = []
    for index, node in enumerate(updated):
        if (
            node.op_id not in output_ids or node.semantic_kind != "attention"
            or node.source_boundary or node.execution.lowering.native_kind.present
            or node.execution.attention.attention_contract.present
            or (node.execution.kernels.present and node.execution.kernels.value.paired_float_sfa.value_or(False))
            or node.role not in {"decode", "prefill", "draft"}
        ):
            continue
        attention = node.execution.attention
        geometry = attention.indexed_attention_geometry
        if not geometry.present or not geometry.value.top_k.value_or(0):
            continue
        resolved_fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase=node.role)
        cache_dtype = canonical_format(resolved_fmt.dtype)
        rows, heads = attention.query_rows.value_or(0), attention.heads.value_or(0)
        if not rows or not heads:
            continue
        request_shapes = tuple(
            RequestShapeRecord(r, (by_request[r].q_len, by_request[r].context))
            for r in node.requests if r in by_request
        )
        sequences = (
            tuple(
                SequenceLengthPair(by_request[r].q_len, by_request[r].context + by_request[r].q_len)
                for r in node.requests if r in by_request
            )
            or attention.sequences
        )
        topk = geometry.value.top_k.value_or(int(plan.index_topk))
        if plan.qk_rope_head_dim > 0 and cache_dtype in FP8_FORMATS:
            if not 1 <= heads <= MAX_HEADS:
                continue
            updated[index] = _bind_a5_fp8_qsfa_node_logical(
                node, model=model, plan=plan, cache_dtype=cache_dtype,
                rows=rows, heads=heads, topk=topk, sequences=sequences, request_shapes=request_shapes,
            )
            continue
        if (
            node.role == "prefill" and node.sharding.cp.value_or(1) == 1
            and cache_dtype in _A5_FLOAT_KV_DTYPES
            and cache_dtype == canonical_format(model.kv_dtype)
            and canonical_format(node_primary_dtype(node).value) == cache_dtype
            and (heads <= SFA_MAX_GENERIC_QUERY_GROUP_SIZE or heads == SFA_PADDED_QUERY_GROUP_SIZE)
        ):
            if plan.qk_rope_head_dim == 0:
                meta_node, bound_node = bind_nope_a5_sparse_mla_logical(
                    node, plan=plan, rows=rows, heads=heads, topk=topk,
                    sequences=sequences, request_shapes=request_shapes,
                )
                insertions.append((index, meta_node))
                updated[index] = bound_node
            else:
                updated[index] = _bind_a5_float_sfa_prefill_node_logical(
                    node, plan=plan, rows=rows, heads=heads,
                    sequences=sequences, request_shapes=request_shapes,
                )
    for offset, (idx, meta_node) in enumerate(insertions):
        updated.insert(idx + offset, meta_node)
    return tuple(updated)
