# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Checkpoint parameter planes and expert placement for source obligations."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import prod
from re import sub
from types import MappingProxyType
from typing import TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DTypeCode,
    LayerQuantBinding,
    domain_id_text,
)
from mindie_agent.sim.ir.conservation import (
    BitAffineIndexMap,
    DirectedInputBinding,
    ObligationKind,
    PortName,
    SafetensorsTensorName,
    SourceObligationEntry,
    SourcePlaneKind,
    StepComponent,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import MX_SCALE_GROUP_SIZE, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software

from .checkpoint_reader import (
    SAFETENSORS_BITS_PER_BYTE,
    CheckpointManifest,
    EngramStorageMode,
    _extract_pattern_and_coords,
    _infer_scope,
    _split_tensor_suffix,
    _tensor_name,
    bits_per_elem,
)
from .expert_slots import ROUTED_TERMS, expert_slot_plan
from .weight_terms import WeightTerm, _ceil_div


@dataclass(frozen=True, slots=True)
class ExpertRoute:
    """Ordered logical expert activations and optional global EPLB slot selections."""

    exec_layer_idx: int
    logical_expert_ids: tuple[int, ...]
    physical_slot_ids: tuple[int, ...] = ()
    replica: int = 0

    def __post_init__(self) -> None:
        if (self.exec_layer_idx < 0 or self.replica < 0
                or (self.physical_slot_ids and len(self.physical_slot_ids) != len(self.logical_expert_ids))):
            raise ModelingError("source_expert_route_invalid")


@dataclass(frozen=True, slots=True)
class ParameterSite:
    stage: int
    prefix: str
    exec_idx: Slot[int] = EMPTY_SLOT
    native_id: Slot[int] = EMPTY_SLOT


ExpertPlacement: TypeAlias = tuple[int, int]
ParameterObligation: TypeAlias = tuple[SourceObligationEntry, DirectedInputBinding]
_ParameterKind: TypeAlias = tuple[ObligationKind, SourcePlaneKind]


# A fused logical operator can consume several independently stored tensors.
# These names are the frontend's operation and linear-role declarations.
_LINEAR_CONSUMERS = MappingProxyType({
    "embedding": ("embedding", "draft_embedding"),
    "lm_head": ("lm_head",),
    "draft.lm_head": ("lm_head", "draft_output_head", "confidence_head", "markov_head"),
    "draft.projection.features": ("draft_features", "draft_input_proj"),
    "gqa.qkv": ("q_proj", "k_proj", "v_proj", "q_proj_bias", "k_proj_bias", "v_proj_bias"),
    "gqa.output": ("o_proj",),
    "dense_mlp.gate_up": ("dense_gate", "dense_up"),
    "dense_mlp.down": ("dense_down",),
    "moe.expert.up": ("expert_gate", "expert_up"),
    "moe.expert.down": ("expert_down", "expert_scale"),
    "moe.shared.gate_up": ("shared_gate", "shared_up"),
    "moe.shared.down": ("shared_down",),
    "mla.o": ("o_proj",),
    "mla.o_a": ("wo_a",),
    "mla.o_b": ("wo_b",),
    "mla.g": ("mla_g",),
    "mla.kv_a": ("kv_a", "wkv"),
    "mla.q_absorb": ("kv_b",),
    "mla.v_expand": ("kv_b",),
    "gdn.beta_alpha": ("gdn_ba",),
    "gdn.qkvz": ("gdn_qkvz",),
    "gdn.o": ("gdn_o",),
    "kda.g_b": ("kda_g_b",),
})

_OP_CONSUMERS = MappingProxyType({
    "analysis_input": ("entry",),
    "iteration_input": ("entry",),
    "norm1": ("input_norm",),
    "norm2": ("post_attn_norm", "pre_ffn_norm"),
    "kv_norm": ("kv_a_norm",),
    "q_norm": ("q_a_norm", "q_norm"),
    "q_head_norm": ("q_norm",),
    "qkv_a": ("q_a", "kv_a"),
    "gate_up": ("dense_gate", "dense_up"),
    "rope": ("q_norm", "k_norm"),
    "short_convolution": ("gdn_conv", "kda_q_conv", "kda_k_conv", "kda_v_conv"),
    "delta_gates": ("gdn_A_log", "gdn_dt_bias"),
    "linear_output_norm_gate": ("gdn_norm", "kda_o_norm"),
    "recurrent_scan0": ("kda_A_log", "kda_dt_bias", "gdn_A_log", "gdn_dt_bias"),
    "linear_qkvbfg_a": ("kda_q", "kda_k", "kda_v", "kda_b", "kda_f_a", "kda_g", "kda_g_a"),
    "linear_bfg": ("kda_b", "kda_f_a", "kda_f_b", "kda_g"),
    "linear_gate": ("kda_g", "kda_g_a"),
    "index_q": ("indexer_wq",),
    "index_wq": ("indexer_wq", "index_qk_proj", "sparse_indexer_q"),
    "index_k": ("indexer_wk",),
    "index_k_weights": ("indexer_wk", "indexer_weights"),
    "index_pool_gate": ("indexer_pool_gate",),
    "index_pool_compress": ("indexer_pool_ape",),
    "index_wk": ("indexer_wk", "sparse_indexer_k"),
    "index_wz": ("sparse_indexer_z",),
    "index_norm": ("indexer_k_norm", "indexer_k_norm_bias"),
    "index_q_norm": ("indexer_q_norm",),
    "index_k_norm": ("indexer_k_norm", "indexer_k_norm_bias"),
    "index_weights": ("indexer_weights", "sparse_indexer_w"),
    "index_scores": ("ssmax_s",),
    "index_compress_values": ("indexer_wk",),
    "index_compress_gates": ("indexer_gate",),
    "index_compress_pool": ("indexer_ape",),
    "index_compress_norm": ("indexer_k_norm",),
    "cann_key_pool": ("indexer_wk", "indexer_pool_ape", "indexer_pool_gate"),
    "compress_pool": ("compressor_ape",),
    "compress_norm": ("compressor_norm",),
    "compress_values": ("compressor_wkv",),
    "compress_gates": ("compressor_gate",),
    "moe_gating_topk": ("router_correction_bias",),
    "router_correction_bias": ("router_correction_bias",),
    "route_scale": ("router_scale",),
    "router_norm": ("router_scale",),
    "hc_head_proj": ("hc_head_fn",),
    "hc_head_sigmoid": ("hc_head_scale", "hc_head_base"),
    "attention.hc_project": ("hc_attn_fn",),
    "attention.hc_affine": ("hc_attn_scale", "hc_attn_base"),
    "attention.hc_norm": ("hc_attn_norm", "input_norm"),
    "attention.hc_up": ("hc_attn_up",),
    "attention.hc_down_inject": ("hc_attn_down_inject",),
    "attention.attn_res_fwd": ("attn_res_norm", "attn_res_proj", "input_norm"),
    "ffn.hc_project": ("hc_ffn_fn",),
    "ffn.hc_affine": ("hc_ffn_scale", "hc_ffn_base"),
    "ffn.hc_norm": ("hc_ffn_norm", "post_attn_norm"),
    "ffn.hc_up": ("hc_ffn_up",),
    "ffn.hc_down_inject": ("hc_ffn_down_inject",),
    "ffn.attn_res_fwd": ("mlp_res_norm", "mlp_res_proj", "post_attn_norm"),
    "final.attn_res_fwd": ("output_attn_res_norm", "output_attn_res_proj"),
    "final.hc_head_norm": ("hc_head_norm", "final_norm"),
    "final.hc_head_down": ("hc_head_down",),
    "final.hc_head_up": ("hc_head_up",),
    "shared_gate": ("shared_router",),
    "dit.final.adaln_projection": ("adaln_projection",),
    "dit.noise_prediction": ("noise_prediction",),
    "engram_apply": ("engram_q", "engram_k"),
    "engram_gate": ("engram_gate_wkv",),
    "ple_gate": ("ple_norm_key", "ple_norm_query"),
    "ple_short_conv": ("ple_conv1d", "ple_norm_conv"),
})

_INPUT_NORM_OPERANDS = frozenset({"input_norm", "input_norm_weight", "weight_input_norm", "rmsnorm_gamma_input"})
_SHARED_EXPERT_OPERANDS = ("shared_gate", "shared_up", "shared_down")


class _TableLookup(StrEnum):
    ENGRAM_HOST = "engram_host"
    ENGRAM_GATHER = "engram_gather"
    PLE_HOST_UVA = "ple_host_uva"
    PLE_GATHER = "ple_gather"
    PLE_DEVICE_LOOKUP = "ple_device_lookup"

    def parameter_role(self, table_id: int) -> str:
        if self in (_TableLookup.ENGRAM_HOST, _TableLookup.ENGRAM_GATHER):
            return f"engram_table_{table_id}"
        return f"ple_table_{table_id}"


_TABLE_LOOKUPS = MappingProxyType({op.value: op for op in _TableLookup})


def parameter_consumer_roles(node: LogicalOpNode, packed_projection_ports: tuple[PortName, ...] = ()) -> Iterator[str]:
    name = sub(r"^(?:draft[^.]*\.)?(?:s\d+\.l\d+\.|dit\.l\d+\.)", "", node.op_id)
    linear_role = domain_id_text(node.logical_attrs.linear_role)
    packed_kda = packed_projection_ports if linear_role.startswith("kda.") else ()
    yield name
    if not packed_kda:
        yield from _OP_CONSUMERS.get(name, ())
    table_op, _, table = name.rpartition("_t")
    if table.isdecimal():
        yield table_op
        yield from _OP_CONSUMERS.get(table_op, ())
        if table_op in _TABLE_LOOKUPS:
            yield _TABLE_LOOKUPS[table_op].parameter_role(int(table))
    if linear_role:
        yield from _LINEAR_CONSUMERS.get(linear_role, ())
        if packed_kda:
            for port in packed_kda:
                if port.value == "f":
                    yield from ("kda_f_a", "kda_f_b")
                else:
                    yield f"kda_{port.value}"
        elif linear_role.startswith("kda."):
            yield linear_role.replace(".", "_")
            if name == "linear_qkv" and linear_role == "kda.q":
                yield from ("kda_k", "kda_v")
    if node.semantic_kind in {"rmsnorm_quant", "add_rmsnorm_quant"}:
        if name.startswith(("q_proj.", "q_a.", "qkv.", "qkv_a.", "qkv_a_proj.", "linear_qkv", "linear_q.")):
            yield "input_norm"
        elif name.startswith("q_b."):
            yield "q_a_norm"
        elif name.startswith("latent_up."):
            yield "latent_norm"
        elif "gate_up" in name:
            yield "post_attn_norm"
    if node.semantic_kind == "mla_prolog":
        yield from ("q_proj", "q_a", "q_a_norm", "q_b", "kv_a", "kv_a_norm", "kv_b", "wkv")
        if any(view.port.value in _INPUT_NORM_OPERANDS
               and (not view.producer.present or view.producer.value.value not in node.data_deps)
               for view in node.logical_attrs.source_views):
            yield "input_norm"
    if node.logical_attrs.native_kind == Slot.of(SymbolName(cann_symbols.KvRmsNormRopeCacheV2)):
        yield "kv_a_norm"
    if node.semantic_kind == "megamoe":
        yield from ("expert_gate", "expert_up", "expert_down")
        operands = {view.port.value for view in node.logical_attrs.source_views}
        if all(operand in operands for operand in _SHARED_EXPERT_OPERANDS):
            yield from _SHARED_EXPERT_OPERANDS
    if name.startswith("dual."):
        yield name.removeprefix("dual.").replace("image.", "img.").replace("text.", "txt.")


def parameter_consumer_layer(node: LogicalOpNode) -> int:
    if (
        node.layer_idx < 0
        or domain_id_text(node.logical_attrs.linear_role) == "dit.final"
        or domain_id_text(node.execution.lowering.linear_role) == "dit.final"
    ):
        return -1
    return node.layer_idx


_EXTERNAL_DRAFT_HEADS = frozenset({
    "confidence_head", "draft_final_norm", "draft_input_norm", "draft_input_proj",
    "markov_embed", "markov_head",
})
_NGRAM_EMBEDDING_TERMS = frozenset({"ngram_embedding", "ngram_post_proj"})
_INDEXER_NORMALIZATION = frozenset({"indexer_q_norm", "indexer_k_norm", "indexer_k_norm_bias"})


def target_parameter_is_active(term: WeightTerm, model: ModelSpec, exec_idx: Slot[int]) -> bool:
    """Select the checkpoint tensors read by the target forward component."""
    if not exec_idx.present:
        # The forward body uses the ordinary token embedding and final mixer.
        # The external draft wrapper invokes its own feature projection and heads.
        return term.name not in _NGRAM_EMBEDDING_TERMS and (
            not model.is_standalone_draft or term.name not in _EXTERNAL_DRAFT_HEADS
        )
    plan = model.layer_plans[exec_idx.value]
    if term.name == "latent_norm" and plan.expert_latent_norm_position == "none":
        return False
    # The generic block-sparse and QSA paths score projected Q/K directly.
    if (plan.attention == "gqa" and plan.indexer_kind != "region_csa"
            and (term.name in _INDEXER_NORMALIZATION or term.name == "indexer_weights" and plan.index_kpool == 1)):
        return False
    if term.name in _INDEXER_NORMALIZATION and plan.index_kpool_compress:
        caller = model.cache_policy.native_keypool_caller
        if caller.present:
            return caller.value.tail_capacity != plan.index_kpool
    return True


def catalog_layer_owners(plan: LayerPlan) -> tuple[int, int, int, int, int]:
    """Return KV, index-K, top-k and candidate/index-source owners in contract order."""
    return (plan.kv_owner_layer_id, plan.index_k_owner_layer_id, plan.topk_owner_layer_id,
            plan.candidate_source_layer_id, plan.index_source_layer_id)


@dataclass(frozen=True, slots=True)
class CatalogRoutingRank:
    rank: int
    expert_start: int
    expert_end: int
    tokens: int
    tiler_mode: str
    dispatch_mode: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rank": encode(self.rank), "expert_start": encode(self.expert_start), "expert_end": encode(self.expert_end),
            "tokens": encode(self.tokens), "tiler_mode": encode(self.tiler_mode), "dispatch_mode": encode(self.dispatch_mode),
        }


@dataclass(frozen=True, slots=True)
class CatalogRoutedOccurrence:
    index: int
    expert_count: int
    top_k: int
    group_count: int
    groups_selected: int
    dtype: str
    columns: int
    ub_bytes: int
    cores: int
    ranks: tuple[CatalogRoutingRank, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "index": encode(self.index), "expert_count": encode(self.expert_count), "top_k": encode(self.top_k),
            "group_count": encode(self.group_count), "groups_selected": encode(self.groups_selected),
            "dtype": encode(self.dtype), "columns": encode(self.columns), "ub_bytes": encode(self.ub_bytes),
            "cores": encode(self.cores), "ranks": encode(self.ranks),
        }

    def verify(self, layer: LayerPlan) -> None:
        ep = len(self.ranks)
        experts, groups = self.expert_count, self.group_count
        if (
            min(experts, ep, groups, self.columns, self.ub_bytes, self.cores) <= 0
            or experts > layer.num_experts or experts % ep or experts % groups
            or self.top_k != layer.top_k or not 0 < self.top_k <= self.groups_selected * (experts // groups)
            or groups != (layer.router_groups or 1)
            or self.groups_selected != (layer.router_group_topk or 1)
            or not 1 <= self.groups_selected <= groups or not self.dtype
        ):
            raise ModelingError(f"catalog_reduction_invalid_routing_geometry:{self.index}")
        size = experts // ep
        if any(rank.rank != n or (rank.expert_start, rank.expert_end) != (n * size, (n + 1) * size)
               or rank.tokens <= 0 or not rank.tiler_mode or not rank.dispatch_mode
               for n, rank in enumerate(self.ranks)):
            raise ModelingError(f"catalog_reduction_invalid_expert_owner_or_dispatch:{self.index}")

    @property
    def regime(self) -> tuple[str, int, int, int, tuple[tuple[str, str], ...]]:
        return self.dtype, self.columns, self.ub_bytes, self.cores, tuple(
            (rank.tiler_mode, rank.dispatch_mode) for rank in self.ranks
        )


def verify_reduced_routing(
    plans: Sequence[LayerPlan], retained_indices: tuple[int, ...],
    full: tuple[tuple[int, str], ...],
    full_routing: tuple[CatalogRoutedOccurrence, ...], retained_routing: tuple[CatalogRoutedOccurrence, ...],
) -> None:
    for indexes, receipts in ((tuple(range(len(plans))), full_routing), (retained_indices, retained_routing)):
        if tuple(row.index for row in receipts) != tuple(i for i in indexes if plans[i].ffn == "moe"):
            raise ModelingError("catalog_reduction_routing_occurrence_inventory_mismatch")
        for row in receipts:
            row.verify(plans[row.index])
    if any(row.expert_count != plans[row.index].num_experts for row in full_routing):
        raise ModelingError("catalog_reduction_full_expert_inventory_mismatch")
    full_regimes = {(full[row.index], row.regime) for row in full_routing}
    retained_regimes = {(full[row.index], row.regime) for row in retained_routing}
    full_by_index = {row.index: row for row in full_routing}
    if full_regimes != retained_regimes or any(
        row.regime != full_by_index[row.index].regime for row in retained_routing
    ):
        raise ModelingError("catalog_reduction_crossed_tiler_or_dispatch_threshold")
    if any(row.expert_count != full_by_index[row.index].expert_count for row in retained_routing):
        raise ModelingError("catalog_reduction_retained_expert_inventory_mismatch")


def native_layer_id(plan: LayerPlan) -> int:
    return plan.native_layer_id if plan.native_layer_id >= 0 else plan.index


_AFFINE_MAP_CACHE_SIZE = 1024


@_bounded_lru_cache(maxsize=_AFFINE_MAP_CACHE_SIZE)
def contiguous_map(shape: tuple[int, ...], bits: int, *, row_padded: bool = False) -> BitAffineIndexMap:
    strides: list[int] = []
    stride = bits
    for index, size in enumerate(reversed(shape)):
        strides.append(stride)
        stride *= size
        if index == 0 and row_padded:
            stride = _ceil_div(stride, SAFETENSORS_BITS_PER_BYTE) * SAFETENSORS_BITS_PER_BYTE
    return BitAffineIndexMap(shape, 0, tuple(reversed(strides)), bits)


def expert_placements(
    plan: LayerPlan, parallel: ParallelSpec, runtime: Slot[Software], route: Slot[ExpertRoute],
) -> tuple[ExpertPlacement, ...]:
    routing = runtime.value.routing if runtime.present else {}
    layout = expert_slot_plan(plan, parallel, routing=routing)
    placed = tuple(expert for rank in range(layout.ranks) for ids in layout.split_expert_ids(rank) for expert in ids)
    if not route.present:
        return tuple((expert, slot) for slot, expert in enumerate(placed))
    row = route.value
    by_expert: dict[int, list[int]] = {}
    for slot, expert in enumerate(placed):
        by_expert.setdefault(expert, []).append(slot)
    selected: list[ExpertPlacement] = []
    for ordinal, expert in enumerate(row.logical_expert_ids):
        owners = by_expert.get(expert)
        if not owners:
            raise ModelingError(f"source_expert_not_placed:{plan.index}:{expert}")
        physical = (row.physical_slot_ids[ordinal] if row.physical_slot_ids
                    else owners[(ordinal + row.replica + expert) % len(owners)])
        if physical not in owners:
            raise ModelingError(f"source_expert_slot_mismatch:{plan.index}:{expert}:{physical}")
        selected.append((expert, physical))
    return tuple(selected)


def _kind(suffix: str) -> _ParameterKind:
    if suffix.endswith("bias"):
        return "bias", "bias"
    if suffix.endswith(("offset", "zeros", "zero_point")):
        return "scale", "zero_point"
    if "scale" in suffix:
        return "scale", "scale"
    return "weight", "payload"


def _emit(
    component: StepComponent, replica: int, site: ParameterSite, role: str,
    suffix: str, name: str, dtype: str, shape: tuple[int, ...], *,
    expert: Slot[int] = EMPTY_SLOT, port_suffix: str = "", row_padded: bool = False,
) -> ParameterObligation:
    kind, plane = _kind(suffix)
    entry = SourceObligationEntry(component, site.native_id, expert, role, suffix, kind, dtype)
    binding = DirectedInputBinding(
        replica, site.stage, site.exec_idx, site.native_id, role, PortName(suffix + port_suffix),
        "weight_plane", SafetensorsTensorName(name), plane, 0,
        contiguous_map(shape, bits_per_elem(dtype), row_padded=row_padded),
    )
    return entry, binding


def _resolved_source_dtype(term: WeightTerm, binding: Slot[LayerQuantBinding], dtype: str) -> str:
    if not binding.present:
        return dtype
    row = binding.value
    family = term.category.partition(".")[0]
    if family in {"attn", "mla", "mla_absorb", "mqa"}:
        return row.attn_o_weight if term.linear_role in {"attn.o", "mla.o", "mla.o_a", "mla.o_b"} else row.attn_qkv_weight
    if family == "routed_expert":
        return row.ffn_routed_weight
    if family == "shared_expert":
        return row.ffn_shared_weight
    return dtype


def _is_quantized_ple_table(term: WeightTerm, quant: QuantSpec) -> bool:
    return term.name.startswith("ple_table_") and EngramStorageMode(quant.engram_table_mode).device_quantized


def _metadata_planes(term: WeightTerm, quant: QuantSpec, dtype: str) -> Iterator[tuple[str, str, tuple[int, ...]]]:
    rows, cols = term.rows, term.cols
    fmt = dtype.lower()
    family = term.category.partition(".")[0]
    block_rows, block_cols = quant.weight_block
    scale_format = quant.scale_format
    group = max(1, quant.expert_block)
    if _is_quantized_ple_table(term, quant):
        storage = EngramStorageMode(quant.engram_table_mode)
        scale_dtype = DTypeCode.FP32 if storage.device_int8 else DTypeCode.FP8_E8M0
        yield "weight_scale", scale_dtype.value, (rows, _ceil_div(cols, MX_SCALE_GROUP_SIZE))
        return
    if family == "engram_table" and fmt != "bf16":
        group, scale_format = MX_SCALE_GROUP_SIZE, "fp8_e8m0"
    elif fmt in {"mxfp4", "fp4", "fp4_e2m1"}:
        scale_format = "fp8_e8m0"
    elif fmt in {"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8"}:
        if block_rows <= 0 or block_cols <= 0:
            raise ModelingError(f"source_weight_scale_block_missing:{term.name}")
        yield "weight_scale", scale_format, (_ceil_div(rows, block_rows), _ceil_div(cols, block_cols))
        return
    elif fmt in {"int8", "w8a8"}:
        groupwise = fmt == "int8" and quant.activation_format in {"bf16", "fp16", "bfloat16", "float16"}
        if not groupwise:
            group = 1
        elif block_cols > 1:
            group = block_cols
        shape = (rows, _ceil_div(cols, group)) if group > 1 else (rows,)
        yield "weight_scale", scale_format, shape
        if (groupwise and not quant.weight_symmetric) or (not groupwise and quant.int8_weight_metadata != "scale_only"):
            yield "weight_offset", scale_format, shape
        return
    elif fmt not in {"int4", "w4a8", "w4a16", "int4_weight"}:
        return
    shape = (rows, _ceil_div(cols, group)) if group > 1 else (rows,)
    yield "weight_scale", scale_format, shape
    if fmt in {"int4", "w4a16", "int4_weight"} and group > 1 and not quant.weight_symmetric:
        yield "weight_offset", scale_format, shape


def _term_obligations(
    term: WeightTerm, site: ParameterSite, component: StepComponent, replica: int,
    base_quant: QuantSpec, layer_quant: Slot[LayerQuantBinding], *,
    placement: Slot[ExpertPlacement] = EMPTY_SLOT, occurrence: str = "",
) -> Iterator[ParameterObligation]:
    expert: Slot[int] = Slot.of(placement.value[0]) if placement.present else EMPTY_SLOT
    quant = term.quant.value_or(base_quant).for_category(term.category)
    if expert.present and term.name in ROUTED_TERMS:
        quant = quant.for_expert(expert.value)
    dtype = quant.source_format_for(term.category)
    if _is_quantized_ple_table(term, quant):
        dtype = EngramStorageMode(quant.engram_table_mode).payload_dtype.value
    if not (expert.present and term.quant.value_or(base_quant).for_category(term.category).expert_quant_overrides):
        dtype = _resolved_source_dtype(term, layer_quant, dtype)
    suffix = "bias" if term.name.endswith("_bias") else "weight"
    shape = (term.rows,) if term.cols == 1 and (suffix == "bias" or term.category == "norm") else (term.rows, term.cols)
    count = (term.count,) if term.count > 1 and not expert.present else ()
    if expert.present:
        stem = f"{site.prefix}.experts.{expert.value}.{term.name}"
        port_suffix = f".expert{expert.value}.slot{placement.value[1]}.{occurrence}"
    else:
        stem = f"{site.prefix}.{term.name}"
        port_suffix = ""
    role = term.name
    if term.parameter_instance.endswith((".img", ".txt")):
        stream = term.parameter_instance.rsplit(".", 1)[1]
        stem = f"{site.prefix}.{stream}.{term.name}"
        role = f"{stream}.{role}"
    yield _emit(component, replica, site, role, suffix, f"{stem}.{suffix}", dtype, count + shape,
                expert=expert, port_suffix=port_suffix, row_padded=bits_per_elem(dtype) < SAFETENSORS_BITS_PER_BYTE)
    if suffix == "weight":
        for auxiliary, scale_dtype, scale_shape in _metadata_planes(term, quant, dtype):
            yield _emit(component, replica, site, role, auxiliary, f"{stem}.{auxiliary}", scale_dtype,
                        count + scale_shape, expert=expert, port_suffix=port_suffix)


def catalog_parameter_obligations(
    terms: Iterable[WeightTerm], site: ParameterSite, component: StepComponent, replica: int,
    base_quant: QuantSpec, layer_quant: Slot[LayerQuantBinding] = EMPTY_SLOT,
    placements: Slot[tuple[ExpertPlacement, ...]] = EMPTY_SLOT,
) -> Iterator[ParameterObligation]:
    for term in terms:
        if not term.source_owned:
            continue
        if term.rows < 1 or term.cols < 1 or term.count < 1:
            raise ModelingError(f"source_weight_shape_invalid:{site.prefix}:{term.name}")
        if term.name not in ROUTED_TERMS or not placements.present:
            yield from _term_obligations(term, site, component, replica, base_quant, layer_quant)
            continue
        for ordinal, placement in enumerate(placements.value):
            yield from _term_obligations(
                term, site, component, replica, base_quant, layer_quant,
                placement=Slot.of(placement), occurrence=str(ordinal),
            )


def manifest_parameter_obligations(
    manifest: CheckpointManifest, component: StepComponent, replica: int,
    sites: dict[int, ParameterSite], global_stages: tuple[int, ...], *,
    embeddings: bool, final: bool, placements: dict[int, tuple[ExpertPlacement, ...]],
) -> Iterator[ParameterObligation]:
    for tensor in sorted(manifest.tensors, key=_tensor_name):
        if prod(tensor.shape) == 0:
            continue
        scope = _infer_scope(tensor.name)
        if component == "target" and scope != "target":
            continue
        if component == "vision_encoder" and scope not in {"vision", "projector"}:
            continue
        module, suffix, _ = _split_tensor_suffix(tensor.name)
        if not suffix:
            tail = tensor.name.rpartition(".")[2]
            if tail in {"qweight", "weight_packed", "scales", "qzeros", "zero_point"}:
                module, suffix = tensor.name.rsplit(".", 1)
        role, native, expert = _extract_pattern_and_coords(module)
        # Wildcards in the normalized checkpoint path are unsuitable for domain IDs.
        suffix = suffix or "weight"
        if native.present:
            site = sites.get(native.value)
            if site is None:
                continue
        else:
            if not global_stages:
                continue
            is_embedding = any(part.startswith(("embed", "patch_embed")) for part in module.split("."))
            if not (embeddings if is_embedding else final):
                continue
            site = ParameterSite(global_stages[0] if is_embedding else global_stages[-1], "")
        if expert.present and site.exec_idx.present and site.exec_idx.value in placements:
            for ordinal, (logical, physical) in enumerate(placements[site.exec_idx.value]):
                if logical == expert.value:
                    yield _emit(component, replica, site, role, suffix, tensor.name, tensor.dtype, tensor.shape,
                                expert=expert, port_suffix=f".expert{logical}.slot{physical}.{ordinal}")
        else:
            yield _emit(component, replica, site, role, suffix, tensor.name, tensor.dtype, tensor.shape, expert=expert)
