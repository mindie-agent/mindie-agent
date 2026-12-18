# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared type aliases, domain tables, and pure-SSA IR accessors for hub lowering."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias, TypeGuard, TypeVar, get_args

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.hub.abi.types import engram_lookup_ports, native_index_port
from mindie_agent.sim.hub.graph_rewrite import (
    ATTN_RES_INPUTS as ATTN_RES_INPUTS,
)
from mindie_agent.sim.hub.graph_rewrite import (
    HC_NATIVE_ROLES,
)
from mindie_agent.sim.hub.graph_rewrite import (
    is_attn_res as is_attn_res,
)
from mindie_agent.sim.hub.graph_rewrite import (
    node_source_ids as node_source_ids,
)
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import conservation as _cs
from mindie_agent.sim.ir import domain_types as _dt
from mindie_agent.sim.ir import feature_plan as _fp
from mindie_agent.sim.ir import hub_contracts as _hc
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import leaf_program as _lp
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_contracts as _oc
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import ABI_V3_NZ, ABI_V4_NZ
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import SCATTER_CACHE_ABI
from mindie_agent.sim.prediction.operators.triton import VECTOR_TRITON_KERNELS
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.prediction.values.contracts import LoweringValue
from mindie_agent.sim.prediction.values.typed import (
    batched_matrix_weight_shape,
    transpose_batch_view,
)
from mindie_agent.sim.schema.abi import OPERAND_LAYOUTS, AbiQueryKey, OperandLayout, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.json_wire import literal_names
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.stack_contracts import ManifestBinding
from mindie_agent.sim.schema.workload import RequestView

from . import ssa_ops as _sh

Node: TypeAlias = _lg.LogicalOpNode
Graph: TypeAlias = _lg.LogicalModelGraph
HwEnv: TypeAlias = _b.ResolvedHardwareEnv
AbiSnap: TypeAlias = _hc.CannAbiSnapshot
Policy: TypeAlias = _hc.StackBindingPolicy
QuantBind: TypeAlias = _hc.LayerQuantBinding
AbiCap: TypeAlias = _b.ResolvedAbiCapability
CacheAbi: TypeAlias = _b.CacheDtypeBinding
RuntimeSlot: TypeAlias = Slot[_b.RuntimeEnvSemantics]
CommSlot: TypeAlias = Slot[_pp.HcclCommGroup]
FeatSlot: TypeAlias = Slot[_fp.ResolvedFeaturePlan]
LayerSlot: TypeAlias = Slot[LayerPlan]
SpecSlot: TypeAlias = Slot[_ll.SpeculativeStepContract]
RouteSlot: TypeAlias = Slot[_ll.RoutingRealizationContract]
VecSlot: TypeAlias = Slot[_os.VectorSemantics]
Ports: TypeAlias = tuple[_ll.TensorPortContract, ...]
PortSig: TypeAlias = OperandPortSig
Shape: TypeAlias = tuple[int, ...]
Edges: TypeAlias = tuple[tuple[str, ...], tuple[str, ...]]
Values: TypeAlias = tuple[LoweringValue, ...]
AbiPorts: TypeAlias = tuple[OperandPortSig, ...]
PortPair: TypeAlias = tuple[AbiPorts, AbiPorts]
Requests: TypeAlias = tuple[RequestView, ...]
NodesById: TypeAlias = Mapping[str, Node]
ValuesById: TypeAlias = Mapping[str, Values]
PortSpec: TypeAlias = tuple[str, str, Shape]
TextVal: TypeAlias = str | _b.DTypeCode | _dt.AxisName | _dt.SymbolName | _cs.PortName | _cs.NodeId | _b.OpFamilyId

_T = TypeVar("_T")
_COMPUTE_PRECISIONS: Final[tuple[_lp.ComputePrecision, ...]] = get_args(_lp.ComputePrecision)


class PlanAbiResolver(_hc.AbiCapabilityResolver, Protocol):
    def resolve_abi(
        self, *, logical_op: Node, hw: HwEnv, cann_abi_snapshot: AbiSnap, stack_policy: Policy,
        quant_binding: QuantBind, requested_layout: str, feature_plan: FeatSlot = _ES,
        abi_query: Slot[AbiQueryKey] = _ES, manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> AbiCap: ...


RANK_2: Final[Literal[2]] = 2
RANK_3: Final[Literal[3]] = 3
RANK_4: Final[Literal[4]] = 4
RANK_5: Final[Literal[5]] = 5
FLOPS_PER_MAC: Final[int] = 2
MSD_W4A8_FLOP_MULTIPLIER: Final[int] = 2
BITS_PER_BYTE: Final[int] = 8
INDEX_CACHE_DEFAULT_PAGE_SIZE: Final[int] = 128
INDEXER_COMPRESS_EPILOG: Final[str] = "IndexerCompressEpilogV2"
INDEXER_COMPRESS_GROUP: Final[int] = 128
MX_SCALE_DEFAULT_GROUP: Final[int] = 32
MX_SCALE_PACK: Final[int] = 2

AGMM_KINDS: Final[frozenset[str]] = frozenset({"all_gather_matmul", "mc2_all_gather_matmul"})
MC2_MATRIX_KINDS: Final[frozenset[str]] = AGMM_KINDS | {"matmul_reduce_scatter", "mc2_matmul_reduce_scatter"}
PURE_COPY_FAMILIES: Final[frozenset[str]] = frozenset({"copy", "slice", "tensor_copy", "contiguous_tensor_move", "tensor_materialization", "engram_rh2d", "transpose",})
_EMPTY_KERNELS: Final[_oe.KernelExecutionDeclarations] = _oe.KernelExecutionDeclarations()
_EMPTY_OPERANDS: Final[_oe.OperandExecutionDeclaration] = _oe.OperandExecutionDeclaration()
_EMPTY_MATRIX: Final[_oe.MatrixExecutionDeclaration] = _oe.MatrixExecutionDeclaration()
_EMPTY_TRANSPORT: Final[_oe.TransportExecutionDeclaration] = _oe.TransportExecutionDeclaration()
_EMPTY_COLLECTIVE: Final[_oe.CollectiveExecutionDeclaration] = _oe.CollectiveExecutionDeclaration()
EMPTY_VIEW: Final[_oc.AttentionTensorView] = _oc.AttentionTensorView()
EMPTY_INDEX: Final[_od.AttentionIndexGeometry] = _od.AttentionIndexGeometry()
EMPTY_MOE_GEOMETRY: Final[_od.MoeTransportGeometry] = _od.MoeTransportGeometry()
EMPTY_FUSED_EXPERT_GEOMETRY: Final[_oc.FusedExpertTransportGeometry] = _oc.FusedExpertTransportGeometry()
_EMPTY_CAPTURE: Final[_oc.PhysicalCaptureDeclaration] = _oc.PhysicalCaptureDeclaration()
_EMPTY_NODES: Final[NodesById] = MappingProxyType({})

_STORAGE_FORMATS = frozenset(literal_names(_ll.StorageFormat))
_MESH_AXES = frozenset(literal_names(MeshAxisName))
COLLECTIVES: Final[frozenset[str]] = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv",})
COLLECTIVE_FAMILY_ALIASES: Final[Mapping[str, str]] = MappingProxyType({"engram_broadcast": "broadcast", "tp_allreduce": "allreduce",})
VECTOR_FAMILY_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "engram_ids": "elementwise", "engram_gather": "index_select", "engram_rh2d": "tensor_copy",
    "engram_apply": "activation", "transpose": "tensor_materialization",
})
MOE_ROUTING_FAMILIES: Final[frozenset[str]] = frozenset({
    "routing", "moe_routing", "moe_gating_topk", "moe_gating_topk_hash",
    "moe_init_routing", "moe_group_list", "moe_unpermute_finalize",
})
STANDALONE_ABI_DISPATCH_FAMILIES: Final[frozenset[str]] = MOE_ROUTING_FAMILIES | {
    "attention_metadata", "reduce", "triangular_solve", "indexer_quant_cache",
    "gated_rmsnorm", "norm_gate", "rotary", "index_pool", *COLLECTIVE_FAMILY_ALIASES,
}
CONVOLUTIONS: Final[frozenset[str]] = frozenset({"causal_conv", "causal_conv1d", "causal_conv1d_fn", "causal_conv1d_update", "short_convolution", "conv1d",})
RECURRENT_FAMILIES: Final[frozenset[str]] = CONVOLUTIONS | {
    "gdn", "linear_attention", "gdn_state", "gdn_output", "gdn_prepare", "kda", "recover_ssm",
    "recurrent", "recurrent_scan", "recurrent_local", "recurrent_output", "recurrent_vector",
}
_SCATTER_CACHE_ENTRY: Final[tuple[str, str]] = ("scatter_pa_kv_cache", "gqa_kv")
_OFFLOAD_CACHE_ENTRY: Final[tuple[str, str]] = ("sparse_kv_offload", "gqa_kv")
CACHE_VARIANTS: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    **dict.fromkeys(("cache_store", "kv_store", "scatter_pa_kv_cache", "kv_cache_write", "kv_compress", "kv_compress_epilog", "token_commit"), _SCATTER_CACHE_ENTRY,),
    "conv_state_copy": ("conv_state_commit", "conv_state"),
    "indexer_slot_manage": ("index_cache_writer", "index_k"),
    "indexer_quant_cache": ("index_cache_writer", "index_k"),
    **dict.fromkeys(("kv_offload_d2h", "kv_offload_h2d", "kv_offload_exchange"), _OFFLOAD_CACHE_ENTRY),
    "cache_transfer": ("pd_kv_handoff_cast", "gqa_kv"),
})
TRIANGULAR_SOLVE_ABIS: Final[frozenset[str]] = frozenset({"merge_16x16_to_64x64_inverse_kernel_kda", "merge_16x16_to_64x64_inverse_kernel", cann_symbols.TriangularSolve,})
OFFLOAD_DIRECTIONS: Final[Mapping[str, Literal["d2h", "h2d"]]] = MappingProxyType({"kv_offload_d2h": "d2h", "kv_offload_h2d": "h2d", "kv_offload_exchange": "d2h",})
SCALE_OUTPUTS: Final[frozenset[str]] = frozenset({"activation_scales", "scale", "index_scales", "pertoken_scale", "per_token_scale", "mx_scale",})
MATRIX_KINDS: Final[frozenset[str]] = frozenset({"gemm", "matrix", "matmul", "grouped_gemm", "grouped_moe", "mx_quant_matrix",})
MLA_FAMILIES: Final[frozenset[str]] = frozenset({"mla", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv",})
INDEXER_FAMILIES: Final[frozenset[str]] = frozenset({"sparse_indexer", "indexer", "lightning_indexer", "pooled_indexer",})
ROUTING_FAMILIES: Final[frozenset[str]] = MOE_ROUTING_FAMILIES | {"mc2", "mc2_protocol", "moe_transport"}
OTHER_COLLECTIVES: Final[frozenset[str]] = frozenset({"collective", "collectives", "pp_p2p", "hccl_boundary", "hccl_local", "hccl_signal", *COLLECTIVE_FAMILY_ALIASES,})
ROUTING_SIDE_ROLES: Final[frozenset[str]] = frozenset({"weights", "probs", "ids", "indices", "expert_idx", "inverse_indices", "expanded_row_idx",})
MATRIX_AUXILIARY_ROLES: Final[frozenset[str]] = ROUTING_SIDE_ROLES | SCALE_OUTPUTS | {"group_list", "bias", "antiquant_scale", "antiquant_offset", "x1_scale", "x2_scale",}
_NON_VEC_RW_FAMS = MLA_FAMILIES | INDEXER_FAMILIES | {"attention", "gqa", "mla_prolog", "key_pool", "recurrent_scan", "gdn", "kda",}
SPLIT_QKV_ROPE_SIMT: Final[str] = "split_qkv_rmsnorm_rope_simt_kernel"
SPLIT_QKV_SHARED_ABI: Final[str] = "split_qkv_rmsnorm_mrope_kernel"
SPLIT_QKV_SYMBOLS: Final[frozenset[str]] = frozenset({SPLIT_QKV_SHARED_ABI, "split_qkv_rmsnorm_rope_kernel", SPLIT_QKV_ROPE_SIMT,})
TRITON_ROTARY_ABIS: Final[frozenset[str]] = frozenset({"_triton_rope", "split_qkv_rmsnorm_rope_kernel", SPLIT_QKV_ROPE_SIMT,})
SITU_MX: Final[str] = "_C_ascend.situ_mx_quant"
GROUPED_SITU_MX: Final[str] = "_C_ascend.grouped_matmul_situ_quant_weight_nz"
KEY_POOL_SYMBOL: Final[str] = _sh.KEY_POOL_SYMBOL
POOL_KEY_INDEXER_SYMBOL: Final[str] = _sh.POOL_KEY_INDEXER_SYMBOL
PREPARE_NONEMPTY_SYMBOL: Final[str] = _sh.PREPARE_NONEMPTY_SYMBOL
QSA_MASK_PREP_NATIVE_KIND: Final[str] = _sh.QSA_FIA_MASK_PREP_NATIVE_KIND
QSA_MASK_SCATTER_NATIVE_KIND: Final[str] = _sh.QSA_FIA_MASK_SCATTER_NATIVE_KIND
QSA_MASK_COPY_NATIVE_KIND: Final[str] = _sh.QSA_FIA_MASK_COPY_NATIVE_KIND
FOLD_INDEXER_CACHE_SYMBOL: Final[str] = "fold_indexer_cache_rows"
SCATTER_CACHE_NATIVE_KIND: Final[str] = SCATTER_CACHE_ABI
MLA_PROLOG_NATIVE_KINDS: Final[frozenset[str]] = frozenset({"MlaPrologV2", cann_symbols.MlaPrologV3, ABI_V3_NZ, ABI_V4_NZ, "MlaPrologV3", "MlaPrologV4",})
VECTOR_TRITON_IDS: Final[frozenset[str]] = frozenset(k.value for k in VECTOR_TRITON_KERNELS)
ROPE_PRECOMPUTE_SYMBOL: Final[str] = "precompute_rope_cos_sin_kernel"
PAIRED_MLA_BUFFER_PREFIX: Final[str] = "paired_mla_pool:"
WEIGHTED_NORMS: Final[frozenset[str]] = frozenset({"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant",})
RECURRENT_ABIS_FAMILIES: Final[frozenset[str]] = frozenset({"recurrent_local", "triangular_solve", "recurrent_scan", "recurrent_output",})
_SPLIT_QKV_ROPE_RECIPES = frozenset({"split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused",})
_ABI_DTYPE_ALIASES = MappingProxyType({
    "fp8_e4m3": "fp8_e4m3fn", "mxfp8": "fp8_e4m3fn", "mxfp8_e4m3": "fp8_e4m3fn",
    "mxfp4": "fp4_e2m1", "fp4": "fp4_e2m1", "e8m0": "fp8_e8m0",
})


def first_slot(*slots: Slot[_T]) -> Slot[_T]:
    return next((slot for slot in slots if slot.present), _ES)


def slot_if(cond: bool, value: _T) -> Slot[_T]:
    return Slot.of(value) if cond else _ES


def slot_opt(value: _T | None) -> Slot[_T]:
    return _ES if value is None else Slot.of(value)


def unslot(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


def enum_text(val: TextVal) -> str:
    return val if isinstance(val, str) else val.value


def dt_code(raw: str | _b.DTypeCode) -> _b.DTypeCode:
    return _b.parse_dtype_code(raw)


def dedupe_str(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items, True))


def parse_compute_precision(raw: str) -> _lp.ComputePrecision:
    return operator_choice(raw, _COMPUTE_PRECISIONS)


def kernels(node: Node) -> _oe.KernelExecutionDeclarations:
    return node.execution.kernels.value_or(_EMPTY_KERNELS)


def operands(node: Node) -> _oe.OperandExecutionDeclaration:
    return node.execution.operands.value_or(_EMPTY_OPERANDS)


def matrix_execution(node: Node) -> _oe.MatrixExecutionDeclaration:
    return node.execution.matrix.value_or(_EMPTY_MATRIX)


def transport(node: Node) -> _oe.TransportExecutionDeclaration:
    return node.execution.transport.value_or(_EMPTY_TRANSPORT)


def collective(node: Node) -> _oe.CollectiveExecutionDeclaration:
    return transport(node).collective.value_or(_EMPTY_COLLECTIVE)


def axis(node: Node) -> str:
    return slot_text(first_slot(node.sharding.group_axis, node.sharding.comm_axis))


def slot_text(slot: Slot[TextVal], default: str = "") -> str:
    return enum_text(slot.value) if slot.present else default


def node_dtype(node: Node) -> str:
    q, lo, li = node.quant, node.logical_outputs, node.logical_inputs
    cands = (
        slot_text(q.source_dtype), lo[0].dtype.value if lo else "",
        slot_text(q.output_dtype), q.output_format.text_or(""),
        li[0].dtype.value if li else "", slot_text(q.input_dtype), q.input_format.text_or(""),
    )
    return next((d for d in cands if d), "")


def node_shape(node: Node) -> Shape:
    p, lo, li = node.ports, node.logical_outputs, node.logical_inputs
    cands = (
        lo[0].shape if lo else (), p.tensor_outputs[0].shape.value_or(()) if p.tensor_outputs else (),
        layout_shape(p.output_layout), p.output_shape.value_or(()),
        li[0].shape if li else (), p.tensor_inputs[0].shape.value_or(()) if p.tensor_inputs else (),
        p.input_shape.value_or(()),
    )
    return next((s for s in cands if s), ())


def node_output_names(node: Node) -> tuple[str, ...]:
    return tuple(spec.name for spec in node.logical_outputs)


def node_deps(node: Node) -> tuple[str, ...]:
    return dedupe_str((*node.data_deps, *node.control_deps))


def node_layout(node: Node) -> str:
    p = node.ports
    out0 = p.tensor_outputs[0].layout if p.tensor_outputs else _ES
    fmt = next((lay.value.format for lay in (p.output_layout, out0) if lay.present and lay.value.format), "")
    return fmt or ("strided" if node.logical_attrs.view.value_or(False) else "ND")


def node_capture(node: Node) -> _oc.PhysicalCaptureDeclaration:
    cap = node.capture.value_or(_EMPTY_CAPTURE)
    return cap if cap.layer.present else replace(cap, layer=Slot.of(node.layer_idx))


def node_link_bytes(node: Node) -> float:
    return derive_node_link_bytes(node)


def node_recurrent_dims(node: Node) -> tuple[int, int, int, int]:
    sh = node_shape(node)
    if len(sh) == RANK_4:
        return sh[0], sh[1], sh[2], sh[3]
    rec = unslot(kernels(node).recurrent)
    gdn = unslot(rec.gdn) if rec is not None else None
    kda = unslot(rec.kda) if rec is not None else None
    raw_sem = unslot(node.semantics)
    sem = raw_sem if isinstance(raw_sem, _os.RecurrentSemantics) else None
    ex = node.execution
    toks = sum(rec.lengths) if rec is not None and rec.lengths else ex.token_work.tokens.value_or(sh[0] if sh else 0)
    h, dk, dv = (
        (gdn.hv, gdn.dk, gdn.dv) if gdn is not None
        else (kda.heads, kda.dk, kda.dv) if kda is not None
        else (sem.v_heads_local, sem.head_k_dim, sem.head_v_dim) if sem is not None
        else (0, 0, 0)
    )
    return (toks, h or ex.attention.heads.value_or(sh[1] if len(sh) >= RANK_3 else 0), dk or ex.recurrent.dk.value_or(0), dv or ex.recurrent.dv.value_or(sh[-1] if sh else 0),)


def native_view_kind(node: Node) -> str:
    if transpose_batch_view(node):
        return "transpose_batchmatmul"
    view = unslot(node.ports.native_tensor_view)
    return view.port.value if view is not None else ""


def attention_geometry(node: Node) -> Slot[_ls.AttentionKernelSpec]:
    _cs.reconcile_attention_node_geometries(node)
    c = unslot(node.execution.attention.attention_contract)
    return Slot.of(c.geometry) if c is not None else _ES


def _is_storage_format(value: str) -> TypeGuard[_ll.StorageFormat]:
    return value in _STORAGE_FORMATS


def is_operand_layout(value: str) -> TypeGuard[OperandLayout]:
    return value in OPERAND_LAYOUTS


def is_mesh_axis(value: str) -> TypeGuard[MeshAxisName]:
    return value in _MESH_AXES


def storage_format(name: str) -> _ll.StorageFormat:
    norm = name.upper()
    return "NZ" if norm.startswith("FRACTAL_NZ") else (norm if _is_storage_format(norm) else "ND")


def is_matrix(kind: str, node: Node) -> bool:
    return (node.execution.lowering.program_kind.text_or("") == "matmul" or kind in MATRIX_KINDS | MC2_MATRIX_KINDS or kind.endswith("_projection"))


def is_vision_op(node: Node) -> bool:
    ex, tw, low = node.execution, node.execution.token_work, node.execution.lowering
    return (node.role == "vision_encode" or node.semantic_kind in {"vision", "vision_merge", "vision_patch_embed", "vision_projector"} or bool(ex.attention.attention_seq_lens)
            or slot_text(low.linear_role).startswith("vision.") or (tw.parameter_id.present and tw.parameter_id.value.value.startswith("vision:")) or tw.patch_embed_kind.present
            or slot_text(low.semantic_family).startswith(("vision_", "aligner_", "patchmerger"))
            or node.ports.vision_slice_start.present or node.ports.vision_slice_shape.present or (ex.kernels.present and ex.kernels.value.vision_bias_width.present))


def is_vision_attention(node: Node) -> bool:
    return node.semantic_kind == "attention_qk" and bool(node.execution.attention.attention_seq_lens)


def is_paired_mla_pool_anchor(node: Node) -> bool:
    p = node.ports
    return node.semantic_kind == "barrier" and p.alias_of.present and bool(p.tensor_outputs) and p.tensor_outputs[0].port.value == "pool"


def is_router_weight_gather(node: Node) -> bool:
    p, ex = node.ports, node.execution
    return (
        node.semantic_kind == "routing" and p.topk_ids_producer.present
        and not p.payload_producer.present and not ex.moe.moe_init_routing.present
        and (slot_text(ex.lowering.native_kind) == "GatherElements" or {"weights", "ids"} <= set(node_output_names(node)))
    )


def is_route_pack_op(node: Node) -> bool:
    return node.semantic_kind == "routing" and (
        (node.ports.topk_ids_producer.present and not is_router_weight_gather(node))
        or node.execution.moe.moe_init_routing.present
        or node.quant.packed_layout.text_or("") == "expert_grouped"
    )


def is_moe_receive_reorder(node: Node) -> bool:
    ins = node.ports.tensor_inputs
    return node.semantic_kind == "routing" and len(ins) == 1 and ins[0].port.value == "expert_ids"


def is_moe_combine_unorder(node: Node) -> bool:
    p = node.ports
    return node.semantic_kind == "routing" and (
        any(b.port.value == "inverse_reorder_map" for b in p.input_bindings.value_or(()))
        or (
            p.payload_producer.present and not p.topk_ids_producer.present
            and not is_moe_receive_reorder(node)
            and "moe_weighted_unpermute" not in node.execution.fusion.semantic_effects
            and operands(node).inverse_index_dtype.present
        )
    )


def is_route_unpack_op(node: Node) -> bool:
    return node.semantic_kind == "routing" and (
        "moe_weighted_unpermute" in node.execution.fusion.semantic_effects
        or (operands(node).inverse_index_producer.present and not is_moe_combine_unorder(node))
    )


def is_swiglu_quantize(node: Node) -> bool:
    return node.semantic_kind == "quantize" and "swiglu" in node.execution.fusion.member_recipes


def is_dynamic_quantize(node: Node) -> bool:
    return node.semantic_kind in {"rmsnorm_quant", "add_rmsnorm_quant"} or (
        node.semantic_kind == "quantize" and not is_swiglu_quantize(node)
        and "situ" not in node.execution.fusion.member_recipes
        and ("activation_scales" in node_output_names(node) or node.ports.primary_output == Slot.of(_cs.PortName("payload")) or node.quant.activation_scale_format.present)
    )


def is_draft_context_query_ready(node: Node) -> bool:
    if node.semantic_kind != "barrier" or node.role != "draft":
        return False
    sh = node_shape(node)
    return (
        node.logical_attrs.barrier_role == Slot.of("draft_ready")
        or (len(sh) == RANK_2 and sh[1] == 0)
        or (sh == (0,) and node.published_call_output_port == Slot.of("draft_ready"))
    )


def is_short_convolution(node: Node) -> bool:
    rec = unslot(kernels(node).recurrent)
    return node.semantic_kind in CONVOLUTIONS or (not node.execution.recurrent.state_contract.present and rec is not None and rec.causal_conv.present)


def is_split_qkv_rope(node: Node) -> bool:
    low = node.execution.lowering
    nat, bnd = unslot(low.native_implementation), unslot(node.execution.fusion.fusion_boundary)
    return (
        slot_text(low.native_kind) in SPLIT_QKV_SYMBOLS
        or (nat is not None and nat.abi_id.value_or("") in SPLIT_QKV_SYMBOLS)
        or (bnd is not None and bnd.implementation.text_or("") in _SPLIT_QKV_ROPE_RECIPES)
        or any(k.value in SPLIT_QKV_SYMBOLS for k in low.native_kinds)
    )


def is_draft_context_rope(node: Node) -> bool:
    return node.role == "draft" and node.semantic_kind == "rotary" and len(node_shape(node)) == 1


def is_sparse_index_remap(node: Node) -> bool:
    return node.execution.lowering.kernel == Slot.of(_dt.SymbolName("_remap_sort"))


def is_sp_right_pad(node: Node) -> bool:
    return node.semantic_kind == "pad" and node.ports.materialization_reason.text_or("") == "right_padding_then_shard_view"


def is_pcp_index_gather(node: Node, by_id: NodesById) -> bool:
    deps = node_deps(node)
    prod_n = by_id.get(deps[0]) if deps else None
    return (
        node.semantic_kind == "allgather" and node.sharding.group_axis == Slot.of(_dt.AxisName("pcp"))
        and prod_n is not None and (
            prod_n.semantic_kind == "indexer_quant_cache"
            or prod_n.execution.attention.cache_kind.text_or("") in {"index_store", "index_scale_store"}
            or (prod_n.semantic_kind == "kv_cache_write" and not prod_n.ports.kv_ports)
        )
    )


def is_dcp_query_allgather(node: Node) -> bool:
    sh = node.sharding
    return node.semantic_kind == "allgather" and sh.group_axis == Slot.of(_dt.AxisName("dcp_tp")) and sh.comm_axis == Slot.of(_dt.AxisName("dcp"))


def is_router_topk_stage(node: Node) -> bool:
    return node.semantic_kind == "topk" and slot_text(node.execution.lowering.semantic_family) == "topk"


def is_ep_combine_op(node: Node) -> bool:
    ph, peer = unslot(transport(node).mc2_phase), unslot(node.sharding.peer_traffic)
    return (node.quant.combine_dtype.present or (peer is not None and peer.direction == "transpose") or (ph is not None and ph.kind.text_or("") == "combine"))


def is_hc_native_op(node: Node) -> bool:
    return node.execution.pointwise.hc_role.text_or("") in HC_NATIVE_ROLES


def abi_dtype(dtype: str) -> str:
    norm = canonical_format(dtype.lower())
    if norm in _ABI_DTYPE_ALIASES:
        return _ABI_DTYPE_ALIASES[norm]
    return norm


def declared_abi_layout(layout: str) -> OperandLayout:
    if not is_operand_layout(layout):
        raise _ME(f"operand_layout_unknown:{layout}")
    return layout


def port(role: str, dtype: str, shape: Shape, layout: str = "ND", *, quant_mode: str = "dense") -> PortSig:
    return OperandPortSig.create(role, abi_dtype(dtype), declared_abi_layout(layout), False, shape, quant_mode, (), "none", (),)


def nq_port(role: str, dtype: str, shape: Shape, layout: str = "ND") -> PortSig:
    return port(role, dtype, shape, layout, quant_mode="none")


def abi_port_list(specs: Iterable[PortSpec]) -> AbiPorts:
    return tuple(port(r, d, s) for r, d, s in specs)


def layout_shape(layout: Slot[_od.TensorLayoutDeclaration]) -> Shape:
    return layout.value.shape.value_or(()) if layout.present else ()


def request_shapes(node: Node) -> tuple[tuple[int, int], ...]:
    return tuple((r.shape[0], r.shape[1]) for r in node.ports.request_shapes if len(r.shape) >= RANK_2)


def tensor_port(tensor: _od.TensorGeometry, role: str, dtype: str) -> PortSig:
    lay = tensor.layout.value.format if tensor.layout.present else ""
    return port(role, slot_text(tensor.dtype, dtype), tensor.shape.value_or(()), lay or "ND")


def native_tensor_port(tensor: _od.TensorGeometry, dtype: str) -> PortSig:
    return native_index_port(tensor_port(tensor, tensor.port.value, dtype))


def native_input_ports(call: _od.NativeCallDeclaration, dtype: str) -> AbiPorts:
    ports = tuple(native_tensor_port(tensor, dtype) for tensor in call.inputs)
    if call.abi_id.text_or("") == cann_symbols.Embedding:
        return tuple(replace(p, quant_mode="none") if p.role == "indices" else p for p in ports)
    if call.abi_id.text_or("") != _ls.SpecializedVectorAbi.ENGRAM_INT8_LOOKUP:
        return ports
    return engram_lookup_ports(ports)


def same_rank_value(left: _T, right: _T) -> bool:
    if left is right or type(left) is not type(right):
        return left is right
    return left.hex() == right.hex() if isinstance(left, float) and isinstance(right, float) else left == right


def declared_cache_row_bytes(node: Node) -> float:
    mem = node.execution.memory
    return mem.cache_row_bytes.value_or(mem.kv_row_bytes.value_or(mem.physical_row_bytes.value_or(0.0)))


def declared_cache_write_bytes(node: Node, *, by_id: NodesById = _EMPTY_NODES, output_dtype: str = "") -> float | None:
    mem, sh = node.execution.memory, node_shape(node)
    mf = unslot(mem.memfabric_call)
    if mf is not None and mf.payload_bytes.present:
        return mf.payload_bytes.value
    nk = node.execution.lowering.native_kind
    if slot_text(nk) == "_store_qsa_rows_kernel" and sh:
        valid = node.execution.attention.valid_store_rows
        peer = valid.present and any(d in by_id and by_id[d].execution.lowering.native_kind == nk for d in node_deps(node))
        return float((valid.value * prod(sh[1:]) if peer else prod(sh)) * dtype_bytes(output_dtype or node_dtype(node)))
    if writes := tuple(a.bytes for a in mem.memory_accesses if a.direction == "write"):
        return float(sum(writes))
    if node.ports.kv_ports and sh:
        return float(sum(ceil(sh[0] * p.heads * p.width * dtype_bytes(p.dtype.value)) for p in node.ports.kv_ports))
    if node.ports.tensor_outputs:
        return float(sum(
            p.storage_bytes.value if p.storage_bytes.present else ceil(prod(p.shape.value) * dtype_bytes(p.dtype.value))
            for p in node.ports.tensor_outputs if p.storage_bytes.present or (p.shape.present and p.dtype.present)
        ))
    row_b = declared_cache_row_bytes(node)
    return float(sh[0]) * row_b if row_b and sh else None


def cache_write_bytes(node: Node, *, by_id: NodesById = _EMPTY_NODES, output_dtype: str = "") -> float:
    val = declared_cache_write_bytes(node, by_id=by_id, output_dtype=output_dtype)
    return 0.0 if val is None else val


def offload_payload_bytes(node: Node) -> int:
    mf, sh, dt = unslot(node.execution.memory.memfabric_call), node_shape(node), node_dtype(node)
    if mf is not None and mf.payload_bytes.present:
        return round(mf.payload_bytes.value)
    wb = cache_write_bytes(node)
    return round(wb) if wb else (ceil(prod(sh) * dtype_bytes(dt)) if sh and dt else 0)


def collective_reduction(node: Node, kind: str) -> Literal["none", "sum", "max", "min", "prod", "avg"]:
    if kind not in {"allreduce", "reduce_scatter"}:
        return "none"
    proto = unslot(collective(node).protocol)
    red = proto.reduction_op_kind if proto is not None else "auto"
    if red == "none":
        raise _ME("collective_requires_reduction_op")
    return node.sharding.reduce_op.value_or("sum") if red == "auto" else red


def typed_input_port_shape(node: Node, names: frozenset[str] = frozenset()) -> Shape:
    t_sh = next((p.shape.value for p in node.ports.tensor_inputs if p.shape.present and (not names or p.port.value in names)), ())
    if t_sh:
        return t_sh
    l_sh = next((s.shape for s in node.logical_inputs if s.shape and (not names or s.name in names)), ())
    return l_sh or (layout_shape(node.ports.source_layout) if not names else ())


def typed_output_port_shape(node: Node) -> Shape:
    p = node.ports
    cands = (p.tensor_outputs[0].shape.value_or(()) if p.tensor_outputs else (), layout_shape(p.output_layout), node.logical_outputs[0].shape if node.logical_outputs else (),)
    return next((s for s in cands if s), ())


def typed_output_storage_shape(node: Node) -> Shape:
    p = node.ports
    lays = (p.tensor_outputs[0].layout if p.tensor_outputs else _ES, p.output_layout, p.target_layout)
    return next((lay.value.storage_shape.value for lay in lays if lay.present and lay.value.storage_shape.present), ())


def shared_dequant_launch_rows(node: Node) -> int:
    """Shared SwiGLU traverses the capture bucket, unlike a routed group list."""
    if (node.semantic_kind != "dequant_swiglu_quant" or node.execution.moe.ffn_category != Slot.of("shared_expert")
            or not node.capture.present or not node.capture.value.graph_captured.value_or(False)):
        return 0
    cap = node.capture.value
    active = cap.graph_active_query_rows.value_or(0)
    launch = cap.graph_physical_query_rows.value_or(0)
    return launch if 0 < active < launch and typed_output_port_shape(node)[:1] == (active,) else 0


def typed_matrix_mnk(node: Node, family: str = "") -> tuple[int, int, int]:
    if family == "dequant_swiglu_quant" or node.semantic_kind == "dequant_swiglu_quant":
        out_sh = typed_output_port_shape(node) or node_shape(node)
        if len(out_sh) >= RANK_2:
            return prod(out_sh[:-1]), out_sh[-1], 0
        m, n, k = (*out_sh, 0, 0, 0)[:RANK_3]
        return m, n, k
    m_sh = unslot(matrix_execution(node).matrix_shape)
    if m_sh is not None and len(m_sh) == RANK_3:
        return m_sh[0], m_sh[1], m_sh[2]
    if (g := unslot(node.logical_attrs.matrix_geometry)) is not None:
        return g.m, g.n, g.k
    out_sh = typed_output_port_shape(node) or node_shape(node)
    if len(out_sh) >= RANK_2:
        in_sh = typed_input_port_shape(node, frozenset({"x", "activation", "input"})) or typed_input_port_shape(node)
        return prod(out_sh[:-1]), out_sh[-1], (in_sh[-1] if in_sh else 0)
    m, n, k = (*out_sh, 0, 0, 0)[:RANK_3]
    return m, n, k


def typed_attention_geometry_tuple(node: Node) -> tuple[int, int, int, int, int]:
    attn, out_sh = node.execution.attention, typed_output_port_shape(node) or node_shape(node)
    if len(out_sh) in {RANK_4, RANK_5}:
        v_d = out_sh[RANK_4] if len(out_sh) == RANK_5 else attn.v_head_dim.value_or(attn.value_head_dim.value_or(out_sh[RANK_3]))
        return out_sh[0], out_sh[1], out_sh[RANK_2], out_sh[RANK_3], v_d
    q_sh, k_sh, v_sh = (typed_input_port_shape(node, frozenset(r)) for r in (("q", "query"), ("k", "key"), ("v", "value")))
    raw_sem = unslot(node.semantics)
    sem = raw_sem if isinstance(raw_sem, _os.AttentionSemantics) else None
    rows = attn.query_rows.value_or(q_sh[0] if q_sh else (out_sh[0] if out_sh else 0))
    kv_rows = k_sh[0] if k_sh else attn.context_rows.value_or(sum(s.context for s in attn.sequences))
    h_fb = q_sh[-RANK_2] if len(q_sh) >= RANK_3 else (out_sh[-RANK_2] if len(out_sh) >= RANK_3 else 0)
    heads = attn.heads.value_or(sem.q_heads_local if sem is not None else h_fb)
    qk_fb = (sem.qk_nope_dim + sem.qk_rope_dim if sem is not None and (sem.qk_nope_dim or sem.qk_rope_dim) else (q_sh[-1] if q_sh else (k_sh[-1] if k_sh else 0)))
    qk_w = attn.head_dim.value_or(qk_fb)
    v_fb = sem.v_head_dim if sem is not None and sem.v_head_dim else (v_sh[-1] if v_sh else (out_sh[-1] if out_sh else qk_w))
    return rows, kv_rows, heads, qk_w, attn.v_head_dim.value_or(attn.value_head_dim.value_or(v_fb))


def typed_rows_width(node: Node, family: str, outputs: Values) -> tuple[int, int]:
    if sh := node_shape(node):
        return prod(sh[:-1]), sh[-1]
    if (
        outputs and outputs[0].logical_shape and not is_matrix(family, node)
        and family not in _NON_VEC_RW_FAMS and not is_route_pack_op(node) and not is_route_unpack_op(node)
    ):
        out_sh = outputs[0].logical_shape
        return prod(out_sh[:-1]), out_sh[-1]
    return 0, 0


def matrix_transposes(node: Node) -> tuple[bool, bool]:
    if weight := batched_matrix_weight_shape(node):
        mat = matrix_execution(node)
        shape = mat.matrix_shape.value_or(())
        transpose = len(shape) == RANK_4 and shape[-1] != shape[-RANK_2] and weight[-1] == shape[-1] and weight[-2] == shape[-2]
        return False, mat.b_transposed.value_or(transpose)
    sem = unslot(node.semantics)
    if isinstance(sem, _os.LinearSemantics):
        return sem.transpose_a, sem.transpose_b
    return operands(node).is_a_trans.value_or(False), matrix_execution(node).b_transposed.value_or(True)


def optional_scale_dtype(raw: str) -> _b.DTypeCode | Literal[""]:
    return "" if raw == "none" else _b.parse_optional_dtype_code(raw)


def scale_kind(dtype: str, quant: str, scale: Slot[LoweringValue]) -> _ll.ScalePlaneKind:
    if not scale.present:
        return "none"
    rules: tuple[tuple[bool, _ll.ScalePlaneKind], ...] = (
        (abi_dtype(scale.value.dtype) == "fp8_e8m0", "e8m0_block1x32"),
        ("group" in quant, "per_group_fp16"),
        ("channel" in quant, "per_channel_fp32"),
        ("turboquant" in dtype or "turboquant" in quant, "per_head_fp32"),
    )
    return next((k for ok, k in rules if ok), "per_token_fp32")


def pair_packed_e8m0_shape(shape: Shape) -> Shape:
    if not shape or shape[-1] % MX_SCALE_PACK == 0:
        return shape
    return (*shape[:-1], ceil(shape[-1] / MX_SCALE_PACK) * MX_SCALE_PACK)


def sparse_mla_prefill(node: Node) -> bool:
    geo = unslot(attention_geometry(node))
    return kernels(node).pcp_sparse_prefill.value_or(False) or (
        node.role == "prefill" and node.semantic_kind in {"attention", "mla", "dsa_sparse_mla"}
        and geo is not None and geo.variant == "dsa_sparse_mla" and geo.kv_dtype in {"bf16", "fp16"}
        and node.execution.attention.compress_ratio.value_or(1) == 1 and not geo.window_size
    )


def native_kind(node: Node) -> str:
    return slot_text(node.execution.lowering.native_kind)


def rotary_params(node: Node, family: str, heads: int, width: int, *, coefficient_dtype: str | _b.DTypeCode = _b.DTypeCode.FP32) -> _ls.RotaryParams:
    attn = node.execution.attention
    if attn.rope_parameters.present:
        return attn.rope_parameters.value
    r_dim, sem = attn.rotary_dim.value_or(width), unslot(node.semantics)
    pos = sem if isinstance(sem, _os.RotaryPositionalSemantics) else None
    partial = family == "inplace_partial_rotary_mul" or native_kind(node) == "InplacePartialRotaryMul"
    return _ls.RotaryParams(
        r_dim, r_dim, attn.heads.value_or(heads), attn.head_dim.value_or(width), dt_code(coefficient_dtype), partial,
        interleaved=pos is not None and pos.rope_variant == "interleaved_1d",
        coefficient_sections=pos.section_dims if pos and pos.rope_variant == "mrope_3d" else (),
    )
