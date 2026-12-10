# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract a complete connected expert graph into a native fused MC2 call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE as DISPATCH_FFN_COMBINE_ABI,
)
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE_BF16,
)
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE_W4A8 as DISPATCH_FFN_COMBINE_W4A8_ABI,
)
from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, SymbolName
from mindie_agent.sim.ir.op_contracts import (
    FusedExpertTransportGeometry,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    MoeTransportGeometry,
    NativeCallDeclaration,
    StructureMembership,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import TransportExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
    from mindie_agent.sim.ir.op_contracts import CollectiveKind
    from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software

RECIPE = "megamoe_arch35"
NATIVE_KIND = cann_symbols.MegaMoe
MSD_INT4_PASSES = 2
MSD_MERGE_OPS_PER_ELEM = 3
_INT4_WEIGHT_FORMATS = frozenset({"int4", "w4a8"})

#: Stock shipping CANN ``dispatch_ffn_combine`` / ``aclnnMegaMoe`` activations.
#: Custom gated variants (``situ``, ``situglu``, ``swigluoai``, ``geglu``,
#: ``gelu_tanh``) require an explicit ABI variant extension rather than silent
#: admission on shipping ``merged`` / ``unmerged_pr`` baselines.
SHIPPING_SUPPORTED_ACTIVATIONS = frozenset({"swiglu", "silu", "gelu"})
EXTENDED_ABI_ACTIVATIONS = frozenset({
    "swigluoai", "swiglustep", "swiglu_clamped", "situglu", "situ", "gelu_tanh", "geglu",
})
SUPPORTED_ACTIVATIONS = SHIPPING_SUPPORTED_ACTIVATIONS
ALL_ACTIVATIONS = SHIPPING_SUPPORTED_ACTIVATIONS | EXTENDED_ABI_ACTIVATIONS
_ELEMENTWISE_ACTIVATIONS = frozenset({"gelu", "gelu_tanh"})
_SHARED_COLLECTIVE_FAMILIES = frozenset({"allgather", "reduce_scatter", "allreduce", "alltoall", "alltoallv"})
_GEMM_SHAPE_RANK = 3
_DEFAULT_COLLECTIVE: Slot[CollectiveKind] = Slot.of("alltoall")
FUSED_MC2_ROUTED_MODE = 2
FUSED_MC2_SHARED_MODE = 3
_FUSED_MC2_MODE_DISPATCH = 1
_DISPATCH_FFN_MAX_EP = 32
_MEGAMOE_MAX_EP = 64
_MEGAMOE_PROVIDER = "cann_ops_transformer"
SUPPORTED_FUSED_MC2_MODES = frozenset({0, FUSED_MC2_ROUTED_MODE, FUSED_MC2_SHARED_MODE})

CANN_MEGAMOE_SOURCE = DeclarationSource(
    name=NATIVE_KIND, repository=_MEGAMOE_PROVIDER, revision="1.0.0",
    path="cann_ops_transformer/ops/mc2/mega_moe/mega_moe.py",
    sha256="a273a05f54da16dc657a507d1cc8022cc7b2b99cbbfbca235a7f3ca916bee34d",
)
UPSTREAM_MEGAMOE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698", relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py",
    source_sha256="7882f9d0847e0303c78f2b216cfc50da9d3d062d6bd6f0cd22c94d1c7e78af0e",
).to_declaration("MegaMoe caller")
PR22333_SITUGLU_SOURCE = replace(UPSTREAM_MEGAMOE_SOURCE, revision="a45c664d76")


BF16_BYTES = 2
FP32_BYTES = 4
INT32_BYTES = 4
MX_GROUP_SIZE = 32
MX_QUANT_OPS_PER_ELEM = 4
SWIGLU_OPS_PER_ELEM = 5
OAI_SWIGLU_OPS_PER_ELEM = 8
SITUGLU_OPS_PER_ELEM = 7
COMBINE_REDUCE_OPS_PER_ELEM = 2

def _activation_ops(activation: str, *, clamped: bool = False) -> int:
    act = str(activation or "swiglu").lower()
    if act == "swigluoai" or clamped:
        return OAI_SWIGLU_OPS_PER_ELEM + MX_QUANT_OPS_PER_ELEM
    if act in {"situglu", "situ"}:
        return SITUGLU_OPS_PER_ELEM + MX_QUANT_OPS_PER_ELEM
    return SWIGLU_OPS_PER_ELEM + MX_QUANT_OPS_PER_ELEM

def _gmm2_in_dim(inter: int, activation: str) -> int:
    """Elementwise activations preserve ``2 * inter``; gated activations halve to ``inter``."""
    return 2 * inter if str(activation or "").lower() in _ELEMENTWISE_ACTIVATIONS else inter

def _merge_matrix_flops_entries(*entries: tuple[str, float]) -> dict[str, float]:
    """Sum physical Cube FLOPs across one or more ``(dtype, flops)`` entries."""
    matrix: dict[str, float] = {}
    for dtype_name, flops in entries:
        if flops > 0.0:
            matrix[dtype_name] = matrix.get(dtype_name, 0.0) + flops
    return matrix

def _activation_format(quant: OpQuantContract) -> str:
    return quant.activation_format.value.value if quant.activation_format.present else quant.input_format.text_or("")


def _is_w4a8_msd(quant: OpQuantContract) -> bool:
    """Return True when a grouped GEMM uses Arch22 INT8 activation x INT4 weight MSD."""
    return _activation_format(quant).lower() == "int8" and quant.weight_format.text_or("").lower() in _INT4_WEIGHT_FORMATS


def make_op(
    *,
    op_id: str,
    deps: tuple[str, ...] = (),
    stage: int = 0,
    layer: int = 0,
    requests: tuple[str, ...] = (),
    phase: str = "decode",
    tokens: int,
    hidden: int,
    moe_inter: int,
    top_k: int,
    routed_rows: float,
    w13_bytes: float,
    w2_bytes: float,
    enable_fused_mc2: int = 2,
    ep: int = 1,
    activation: str = "swiglu",
    compute_dtype: str = "fp8_e4m3",
    output_dtype: str = "bf16",
    dispatch_link_bytes: float = 0.0,
    combine_link_bytes: float = 0.0,
    group_axis: str = "ep",
    collective: Slot[CollectiveKind] = _DEFAULT_COLLECTIVE,
    dispatch_peer_traffic: Slot[PeerTraffic] = EMPTY_SLOT,
    combine_peer_traffic: Slot[PeerTraffic] = EMPTY_SLOT,
    source_stage: int | None = None,
    peer_volume_basis: str | None = None,
    shared_inter: int = 0,
    shared_w13_bytes: float = 0.0,
    shared_w2_bytes: float = 0.0,
    shared_compute_dtype: str | None = None,
    gmm1_compute_dtype: str | None = None,
    gmm2_compute_dtype: str | None = None,
    shared_gmm2_compute_dtype: str | None = None,
    gmm1_msd_w4a8: bool = False,
    gmm2_msd_w4a8: bool = False,
    allow_abi_extension: bool = False,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    routing: Slot[RoutingRealizationContract] = EMPTY_SLOT,
) -> OpSpec:
    """Construct a ``megamoe_arch35`` composite ``OpSpec``."""
    act = str(activation or "swiglu").strip().lower()
    allowed_acts = ALL_ACTIVATIONS if allow_abi_extension else SUPPORTED_ACTIVATIONS
    if act not in allowed_acts:
        raise ModelingError(f"megamoe_arch35_unsupported_activation:{act}")
    is_abi_ext = act not in SUPPORTED_ACTIVATIONS
    mc2_mode = int(enable_fused_mc2)
    if mc2_mode not in SUPPORTED_FUSED_MC2_MODES:
        raise ModelingError(f"megamoe_arch35_unsupported_fused_mc2:{mc2_mode}")
    tok, width, inter, k_sel = max(0, int(tokens)), max(1, int(hidden)), max(1, int(moe_inter)), max(1, int(top_k))
    r_rows, shape = max(0.0, float(routed_rows)), (max(0, int(tokens)), max(1, int(hidden)))
    gmm2_in = _gmm2_in_dim(inter, act)
    r_gmm1_flops = 2.0 * r_rows * width * (2 * inter)
    r_gmm2_flops = 2.0 * r_rows * gmm2_in * width
    sh_inter = int(shared_inter) if mc2_mode == FUSED_MC2_SHARED_MODE else 0
    sh_gmm2_in = _gmm2_in_dim(sh_inter, act) if sh_inter > 0 else 0
    s_gmm1_flops = 2.0 * tok * width * (2 * sh_inter) if sh_inter > 0 else 0.0
    s_gmm2_flops = 2.0 * tok * sh_gmm2_in * width if sh_inter > 0 else 0.0
    total_flops = r_gmm1_flops + r_gmm2_flops + s_gmm1_flops + s_gmm2_flops
    g1_msd, g2_msd = bool(gmm1_msd_w4a8), bool(gmm2_msd_w4a8)
    g1_dt = "int4" if g1_msd else str(gmm1_compute_dtype or compute_dtype)
    g2_dt = "int4" if g2_msd else str(gmm2_compute_dtype or compute_dtype)
    sh_comp_dt = str(shared_compute_dtype or g1_dt) if sh_inter > 0 else g1_dt
    sh_g2_dt = str(shared_gmm2_compute_dtype or shared_compute_dtype or g2_dt) if sh_inter > 0 else g2_dt
    r_gmm1_phys = r_gmm1_flops * (MSD_INT4_PASSES if g1_msd else 1)
    r_gmm2_phys = r_gmm2_flops * (MSD_INT4_PASSES if g2_msd else 1)
    matrix_flops_map = _merge_matrix_flops_entries(
        (g1_dt, r_gmm1_phys), (g2_dt, r_gmm2_phys),
        (sh_comp_dt, s_gmm1_flops), (sh_g2_dt, s_gmm2_flops),
    )
    physical_flops = sum(matrix_flops_map.values())
    out_elem = float(dtype_bytes(output_dtype))
    in_aiv_bytes = float(tok * (width * out_elem + k_sel * (FP32_BYTES + INT32_BYTES)))
    out_aiv_bytes = float(tok * width * out_elem)
    sh_w13_b = float(shared_w13_bytes) if sh_inter > 0 else 0.0
    sh_w2_b = float(shared_w2_bytes) if sh_inter > 0 else 0.0
    mte2_b = in_aiv_bytes + float(w13_bytes) + float(w2_bytes) + sh_w13_b + sh_w2_b
    mte3_b, hbm_b = out_aiv_bytes, mte2_b + out_aiv_bytes
    has_ep_comm = mc2_mode >= FUSED_MC2_ROUTED_MODE and int(ep) > 1
    link_b = (float(dispatch_link_bytes) + float(combine_link_bytes)) if has_ep_comm else 0.0
    msd_merge_ops = (
        (r_rows * (2 * inter) * MSD_MERGE_OPS_PER_ELEM if g1_msd else 0.0)
        + (r_rows * width * MSD_MERGE_OPS_PER_ELEM if g2_msd else 0.0)
    )
    clamped_act = (
        semantics.present
        and isinstance(semantics.value, NormPointwiseSemantics)
        and semantics.value.activation.clamp_limit.value_or(0.0) > 0.0
    )
    vec_ops = (
        float(tok * width * MX_QUANT_OPS_PER_ELEM)
        + (r_rows * gmm2_in + (tok * sh_gmm2_in if sh_inter > 0 else 0.0)) * _activation_ops(act, clamped=clamped_act)
        + float(tok * width * (k_sel * COMBINE_REDUCE_OPS_PER_ELEM + (1 if sh_inter > 0 else 0)))
        + msd_merge_ops
    )
    ep_axis = AxisName(group_axis or "ep")
    if has_ep_comm and peer_volume_basis == "group_mean" and not routing.present:
        # The unfused exchanges price probability routing at the group mean.
        if not dispatch_peer_traffic.present:
            dispatch_peer_traffic = Slot.of(PeerTraffic(
                model=Slot.of("uniform_peers"), source_bytes=(dispatch_link_bytes,) * ep,
            ))
        if not combine_peer_traffic.present:
            combine_peer_traffic = Slot.of(PeerTraffic(
                model=Slot.of("uniform_peers"), source_bytes=(combine_link_bytes,) * ep,
            ))
    geometry = FusedExpertTransportGeometry(
        base=MoeTransportGeometry(
            kind=Slot.of("fused_dispatch_ffn_combine"), logical_rows=Slot.of(tok), width=Slot.of(width),
            top_k=Slot.of(k_sel), world_size=Slot.of(max(1, ep)), effective_enable_fused_mc2=Slot.of(mc2_mode),
        ),
        intermediate=inter, shared_intermediate=sh_inter, routed_rows=r_rows,
        dispatch_link_bytes=dispatch_link_bytes, combine_link_bytes=combine_link_bytes,
        dispatch_traffic=dispatch_peer_traffic, combine_traffic=combine_peer_traffic,
        gmm1_msd_w4a8=g1_msd, gmm2_msd_w4a8=g2_msd, abi_variant_extension=is_abi_ext,
    )
    return OpSpec(
        op_id=op_id, deps=deps, family="grouped_gemm", recipe=RECIPE,
        phase=phase, stage=stage, layer=layer, requests=requests,
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype=output_dtype, precision_abi=EMPTY_SLOT, flops=physical_flops,
        matrix_flops_typed=tuple(DTypeFlops(DTypeCode(dtype), amount) for dtype, amount in matrix_flops_map.items()),
        quant=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(output_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
            compute_format=Slot.of(op_enums.parse_numeric_format(compute_dtype)),
        ),
        sharding=OpShardingContract(
            group_axis=Slot.of(ep_axis) if has_ep_comm else EMPTY_SLOT,
            comm_axis=Slot.of(ep_axis) if has_ep_comm else EMPTY_SLOT,
            comm_group_size=Slot.of(max(1, ep)) if has_ep_comm else EMPTY_SLOT,
            source_stage=Slot.of(source_stage) if source_stage is not None else EMPTY_SLOT,
            collective=collective if has_ep_comm else EMPTY_SLOT,
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(NATIVE_KIND)), aclnn_symbol=Slot.of(SymbolName(NATIVE_KIND)),
                native_source=Slot.of(CANN_MEGAMOE_SOURCE),
                source=Slot.of(PR22333_SITUGLU_SOURCE if act in {"situglu", "situ"} else UPSTREAM_MEGAMOE_SOURCE),
                native_call=Slot.of(NativeCallDeclaration(
                    caller=Slot.of(MEGAMOE_ENTRY), native_kinds=(NATIVE_KIND,), source=Slot.of(CANN_MEGAMOE_SOURCE),
                )),
                execution_core=Slot.of("mix"),
            ),
            moe=OpMoeContract(megamoe_geometry=Slot.of(geometry), routing_realization=routing),
            transport=Slot.of(TransportExecutionDeclaration(peer_volume_basis=Slot.of(op_enums.parse_moe_routing_basis(peer_volume_basis))))
            if peer_volume_basis else EMPTY_SLOT,
            pointwise=OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(act))),
            token_work=OpTokenWorkContract(
                expected_rows=Slot.of(r_rows),
                logical_flops=Slot.of(total_flops) if g1_msd or g2_msd else EMPTY_SLOT,
            ),
        ),
        vector_ops=vec_ops, hbm_bytes=hbm_b, mte2_bytes=mte2_b, mte3_bytes=mte3_b,
        link_bytes=link_b, source_boundary="kernel", semantics=semantics,
    )

def allow_abi_extension(runtime: Software | None) -> bool:
    """Return True iff canonical ``stack_track`` is ``target`` or runtime explicitly opts in."""
    fields = runtime.metadata if runtime is not None else ()
    if bool(declared_field(fields, "allow_megamoe_abi_extension").value_or(False)) or bool(
        declared_field(fields, "allow_extended_activation_abi").value_or(False)
    ):
        return True
    single_spine = declared_field(fields, "single_spine").value_or(False)
    raw_track = (
        declared_field(fields, "stack_track").value_or("")
        or (single_spine.get("stack_track") if isinstance(single_spine, Mapping) else None)
        or ""
    )
    track = str(raw_track).strip().lower()
    if track and track not in {"eager", "shipping", "proposed", "target"}:
        raise ModelingError(f"megamoe_invalid_stack_track:{track!r}")
    return track == "target"


def _payload_dtype(quant: OpQuantContract) -> str:
    act = (_activation_format(quant) or quant.compute_format.text_or("")).lower()
    if act in _FP4_PAYLOAD_FORMATS:
        return "fp4_e2m1"
    if act == "int8":
        return "int8"
    if act in _FLOAT_PAYLOAD_FORMATS:
        return act
    return "fp8_e4m3"


def _attach_absorbed_structure_groups(
    ops: Sequence[OpSpec], removed_ids: set[str], target_id: str, mega_op: OpSpec,
) -> list[OpSpec] | None:
    if not any(item.op_id == target_id for item in ops):
        return None
    members = tuple(item for item in ops if item.op_id in removed_ids)
    groups: list[StructureMembership] = [
        replace(group, block=Slot.of("ffn"), member_ids=(NodeId(mega_op.op_id),))
        for item in ops if item.op_id in removed_ids
        for group in item.execution.lowering.structure_subgraphs
        if group.role.text_or("").startswith("grouped_gate_up")
    ]
    if groups:
        lowering = replace(
            mega_op.execution.lowering, structure_subgraphs=tuple(groups),
            structure_subgraph_entries=tuple(groups), structure_subgraph_memberships=tuple(groups),
            structure_block=Slot.of("ffn"), structure_role=Slot.of("body"),
        )
        mega_op = mega_op.with_execution(replace(mega_op.execution, lowering=lowering))
    execution = mega_op.execution
    mega_op = replace(
        mega_op, contraction_members=members,
        execution=replace(execution, fusion=replace(execution.fusion, fusion_semantic_ids=tuple(
            member.op_id for member in members
        ))),
    )
    return [mega_op if item.op_id == target_id else item
            for item in ops if item.op_id == target_id or item.op_id not in removed_ids]


_FP4_PAYLOAD_FORMATS = frozenset({"fp4_e2m1", "mxfp4", "mx_fp4", "mxfp4_e2m1"})
_FLOAT_PAYLOAD_FORMATS = frozenset({"bf16", "fp16", "fp32"})
_FLOAT_DTYPE_NAMES = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})


def _matrix_mxfp_eligible(quant: OpQuantContract) -> bool:
    comp = quant.compute_format.text_or("").lower()
    wfmt = quant.weight_format.text_or("").lower()
    afmt = _activation_format(quant).lower()
    if wfmt in _FLOAT_DTYPE_NAMES or afmt in _FLOAT_DTYPE_NAMES:
        return False
    mx_act = (
        quant.activation_group_size.value_or(0) == MX_GROUP_SIZE
        and quant.activation_scale_format.text_or("") in {"fp8_e8m0", "e8m0"}
    )
    return mx_act and (
        comp in {"fp8_e4m3", "mxfp4", "fp4_e2m1"}
        or wfmt in {"mxfp8", "mxfp4", "fp8_e4m3", "fp4_e2m1"}
    )


def _matrix_int8_eligible(quant: OpQuantContract) -> bool:
    wfmt = quant.weight_format.text_or("").lower()
    afmt = _activation_format(quant).lower()
    return afmt == "int8" and wfmt in {"int8", "int4", "w4a8"}


def _matrix_bf16_eligible(quant: OpQuantContract) -> bool:
    return (
        _activation_format(quant) == quant.weight_format.text_or("")
        == quant.output_format.text_or("") == quant.compute_format.text_or("") == "bf16"
        and quant.linear_method.text_or("") == "dense"
        and not (quant.activation_scale_format.present or quant.weight_scale_format.present)
    )


def _shared_expert_fusable(
    *, sh_ops: Sequence[OpSpec], sh_up: OpSpec | None, sh_down: OpSpec | None,
    join_op: OpSpec | None, unpack_id: str,
    tokens: int, width: int, act_kind: str,
    shared_precision_compatible: bool,
) -> tuple[bool, int]:
    """Validate that the shared expert runs locally on ``tokens`` with no TP collectives."""
    if not (shared_precision_compatible and sh_ops and sh_up is not None and sh_down is not None and join_op is not None):
        return False, 0
    if len(join_op.deps) != 2 or unpack_id not in join_op.deps or sh_down.op_id not in join_op.deps:
        return False, 0
    if any(
        float(item.link_bytes or 0.0) > 0.0
        or str(item.family or "").lower() in _SHARED_COLLECTIVE_FAMILIES
        for item in sh_ops
    ):
        return False, 0
    if len(sh_up.local_shape) != _GEMM_SHAPE_RANK or len(sh_down.local_shape) != _GEMM_SHAPE_RANK:
        return False, 0
    if (int(sh_up.local_shape[0]) != int(tokens) or int(sh_down.local_shape[0]) != int(tokens)
            or int(sh_up.local_shape[2]) != int(width) or int(sh_down.local_shape[1]) != int(width)):
        return False, 0
    sh_up_n, sh_down_k = int(sh_up.local_shape[1]), int(sh_down.local_shape[2])
    if sh_up_n < 2 or sh_up_n % 2 != 0:
        return False, 0
    expected_down_k = sh_up_n if act_kind in _ELEMENTWISE_ACTIVATIONS else (sh_up_n // 2)
    if sh_down_k != expected_down_k:
        return False, 0
    return True, sh_up_n // 2


def try_lower_fused_frame(
    ops: Sequence[OpSpec], by_id: Mapping[str, OpSpec], selected: Mapping[str, JsonValue | None],
    runtime: Software | None, prefix: str, tokens: int, width: int, top_k: int,
    received_assignments: float, ep: int, dtype: str, pack: OpSpec, dispatch: OpSpec,
    combine: OpSpec, unpack: OpSpec, pack_quant: OpSpec | None,
    *, allow_int8_arch22: bool = False, experts: int = 0,
) -> list[OpSpec] | None:
    """Lower a complete connected MoE dispatch->GMM1->act->GMM2->combine frame."""
    e_up = by_id.get(prefix + ".expert_up")
    e_act = by_id.get(prefix + ".expert_act")
    e_down_quant = by_id.get(prefix + ".expert_down.quantize")
    e_down = by_id.get(prefix + ".expert_down")
    up_quant = e_up.quant if e_up is not None else OpQuantContract()
    down_quant = e_down.quant if e_down is not None else OpQuantContract()
    mxfp_eligible = _matrix_mxfp_eligible(up_quant) and _matrix_mxfp_eligible(down_quant)
    int8_eligible = (
        allow_int8_arch22
        and _matrix_int8_eligible(up_quant)
        and _matrix_int8_eligible(down_quant)
    )
    direct_act_down = (
        e_act is not None and e_down is not None
        and e_act.deps == (e_up.op_id,) and e_down.deps == (e_act.op_id,)
    ) if e_up is not None else False
    quant_act_down = (
        e_act is not None and e_down_quant is not None and e_down is not None
        and e_act.deps == (e_up.op_id,)
        and e_down_quant.deps == (e_act.op_id,)
        and e_down.deps == (e_down_quant.op_id,)
    ) if e_up is not None else False
    bf16_eligible = (
        allow_int8_arch22
        and dtype == "bf16" and ep > 1 and direct_act_down and pack_quant is None
        and _matrix_bf16_eligible(up_quant) and _matrix_bf16_eligible(down_quant)
    )
    if not (e_up is not None and e_down is not None
            and e_up.deps == (dispatch.op_id,)
            and (direct_act_down or quant_act_down)
            and combine.deps == (e_down.op_id,)
            and (mxfp_eligible or int8_eligible or bf16_eligible)):
        return None
    if len(e_up.local_shape) != _GEMM_SHAPE_RANK or len(e_down.local_shape) != _GEMM_SHAPE_RANK:
        return None
    up_n, down_k = int(e_up.local_shape[1]), int(e_down.local_shape[-1])
    assert e_act is not None
    act_kind = e_act.execution.pointwise.activation.text_or(e_act.family or "swiglu").lower()
    if act_kind in _ELEMENTWISE_ACTIVATIONS and (
        str(e_act.family or "").lower() == "geglu" or up_n == 2 * down_k
    ):
        act_kind = "geglu"
    algebra = e_act.semantics.value if e_act.semantics.present else None
    act_limit = algebra.activation.clamp_limit.value_or(0.0) if isinstance(algebra, NormPointwiseSemantics) else 0.0
    is_standard_clamped = (
        act_kind in {"swiglu", "silu", "swiglu_clamped"}
        and isinstance(algebra, NormPointwiseSemantics)
        and algebra.activation.alpha == 1.0
        and algebra.activation.beta == 0.0
    )
    if bf16_eligible and (act_kind not in {"swiglu", "silu"} or act_limit > 0.0):
        return None
    allow_ext = allow_abi_extension(runtime)
    if not allow_ext and not is_standard_clamped and (act_limit > 0.0 or act_kind not in SUPPORTED_ACTIVATIONS):
        return None
    if allow_ext and act_kind not in ALL_ACTIVATIONS:
        return None
    if is_standard_clamped:
        act_kind = "swiglu"
    if act_kind in _ELEMENTWISE_ACTIVATIONS:
        if up_n != down_k or up_n < 2 or up_n % 2 != 0:
            return None
        moe_inter = down_k // 2
    else:
        if down_k < 1 or up_n != 2 * down_k:
            return None
        moe_inter = down_k

    raw_level = selected.get("fused_mc2_level") or FUSED_MC2_ROUTED_MODE
    if not isinstance(raw_level, (str, int, float)):
        raise TypeError(
            "int() argument must be a string, a bytes-like object or a real number, "
            f"not '{type(raw_level).__name__}'"
        )
    fused_lvl = int(raw_level)
    if allow_int8_arch22:
        fused_lvl = (_FUSED_MC2_MODE_DISPATCH if bf16_eligible else
                     max(_FUSED_MC2_MODE_DISPATCH, fused_lvl))
    elif fused_lvl not in {FUSED_MC2_ROUTED_MODE, FUSED_MC2_SHARED_MODE}:
        return None
    transport = dispatch.execution.transport
    dispatch_spec = transport.value.moe_dispatch if transport.present else EMPTY_SLOT
    if (dispatch_spec.present and dispatch_spec.value.has_lora) or (
        runtime is not None and bool(declared_field(runtime.metadata, "lora").value_or(False))
    ):
        return None
    if fused_lvl == _FUSED_MC2_MODE_DISPATCH:
        if not 1 < ep <= _DISPATCH_FFN_MAX_EP or not (bf16_eligible or int8_eligible):
            return None
    elif not 1 < ep <= _MEGAMOE_MAX_EP or (
        runtime is not None and _MEGAMOE_PROVIDER not in runtime.environment_declaration.installed_providers
    ):
        return None
    weight_dtype = up_quant.weight_format.text_or("")
    if allow_int8_arch22 and not weight_dtype:
        raise ModelingError(f"fused_mc2_weight_dtype_required:{prefix}")
    w13_b = up_quant.packed_weight_bytes.value_or(0) or max(0.0, e_up.mte2_bytes - received_assignments * width)
    w2_b = down_quant.packed_weight_bytes.value_or(0) or max(0.0, e_down.mte2_bytes - received_assignments * down_k)
    sh_ops = [item for item in ops if item.op_id.startswith(prefix + ".shared.")]
    join_op = by_id.get(prefix + ".join")
    sh_up, sh_down = by_id.get(prefix + ".shared.gate_up"), by_id.get(prefix + ".shared.down")
    sh_up_quant = sh_up.quant if sh_up is not None else OpQuantContract()
    sh_down_quant = sh_down.quant if sh_down is not None else OpQuantContract()
    shared_precision_compatible = (
        mxfp_eligible
        and _matrix_mxfp_eligible(sh_up_quant)
        and _matrix_mxfp_eligible(sh_down_quant)
    ) or (
        int8_eligible
        and all(quant.weight_format.text_or("") == "int8" and _matrix_int8_eligible(quant)
                for quant in (up_quant, down_quant, sh_up_quant, sh_down_quant))
    )
    has_latent_moe = (by_id.get(prefix + ".latent_down") is not None or by_id.get(prefix + ".latent_up") is not None)
    fuse_shared, sh_inter = (
        _shared_expert_fusable(
            sh_ops=sh_ops, sh_up=sh_up, sh_down=sh_down, join_op=join_op,
            unpack_id=unpack.op_id, tokens=int(tokens), width=int(width),
            act_kind=act_kind, shared_precision_compatible=shared_precision_compatible,
        )
        if (fused_lvl == FUSED_MC2_SHARED_MODE and not has_latent_moe
            and isinstance(algebra, NormPointwiseSemantics)
            and any(item.semantics.present and isinstance(item.semantics.value, NormPointwiseSemantics)
                    and item.semantics.value.activation == algebra.activation for item in sh_ops))
        else (False, 0)
    )
    fuse_shared = fuse_shared and sh_inter == moe_inter
    sh_w13 = sh_up_quant.packed_weight_bytes.value_or(0) if fuse_shared else 0.0
    sh_w2 = sh_down_quant.packed_weight_bytes.value_or(0) if fuse_shared else 0.0
    removed_ids = {
        pack.op_id, dispatch.op_id, e_up.op_id, e_act.op_id, e_down.op_id, combine.op_id, unpack.op_id,
    }
    if quant_act_down and e_down_quant is not None:
        removed_ids.add(e_down_quant.op_id)
    if pack_quant is not None:
        removed_ids.add(pack_quant.op_id)
    target_id, mega_deps = unpack.op_id, list(pack.deps)
    for dep in unpack.deps:
        if dep not in removed_ids and dep not in mega_deps:
            mega_deps.append(dep)
    if fuse_shared:
        assert join_op is not None
        removed_ids.update(item.op_id for item in sh_ops)
        removed_ids.add(join_op.op_id)
        target_id = join_op.op_id
        for item in sh_ops:
            for dep in item.deps:
                if dep not in removed_ids and dep not in mega_deps:
                    mega_deps.append(dep)
    if any(dep in removed_ids and dep != target_id for item in ops if item.op_id not in removed_ids for dep in item.deps):
        return None

    forward, reverse = dispatch.sharding, combine.sharding
    group_axis = forward.group_axis if forward.group_axis.present else reverse.group_axis
    source_stage = forward.source_stage if forward.source_stage.present else reverse.source_stage
    peer_volume_basis = transport.value.peer_volume_basis.text_or("") if transport.present else ""

    gmm1_dt = _payload_dtype(up_quant)
    gmm2_dt = _payload_dtype(down_quant)
    mega_op = make_op(
        op_id=target_id, deps=tuple(mega_deps), stage=unpack.stage, layer=unpack.layer,
        requests=unpack.requests, phase=unpack.phase, tokens=int(tokens), hidden=int(width),
        moe_inter=moe_inter, top_k=int(top_k), routed_rows=float(received_assignments),
        w13_bytes=w13_b, w2_bytes=w2_b,
        enable_fused_mc2=fused_lvl if fuse_shared else FUSED_MC2_ROUTED_MODE,
        ep=int(ep), activation=act_kind, compute_dtype=gmm1_dt, output_dtype=dtype,
        gmm1_compute_dtype=gmm1_dt, gmm2_compute_dtype=gmm2_dt,
        gmm1_msd_w4a8=(allow_int8_arch22 and _is_w4a8_msd(up_quant)),
        gmm2_msd_w4a8=(allow_int8_arch22 and _is_w4a8_msd(down_quant)),
        dispatch_link_bytes=float(dispatch.link_bytes), combine_link_bytes=float(combine.link_bytes),
        group_axis=group_axis.value.value if group_axis.present else "ep", collective=forward.collective,
        dispatch_peer_traffic=forward.peer_traffic,
        combine_peer_traffic=reverse.peer_traffic,
        source_stage=source_stage.value if source_stage.present else None,
        peer_volume_basis=peer_volume_basis or None,
        shared_inter=sh_inter if fuse_shared else 0, shared_w13_bytes=sh_w13, shared_w2_bytes=sh_w2,
        shared_compute_dtype=(_payload_dtype(sh_up_quant) if fuse_shared else None),
        shared_gmm2_compute_dtype=(_payload_dtype(sh_down_quant) if fuse_shared else None),
        allow_abi_extension=allow_ext, semantics=e_act.semantics, routing=e_up.execution.moe.routing_realization,
    )
    if allow_int8_arch22:
        effective = fused_lvl if fuse_shared or fused_lvl == _FUSED_MC2_MODE_DISPATCH else FUSED_MC2_ROUTED_MODE
        mega_op = _bind_arch22_fused_mc2_op(mega_op, effective, weight_dtype, experts=experts, ep=ep)
    else:
        moe = mega_op.execution.moe
        mega_op = mega_op.with_execution(replace(
            mega_op.execution, moe=replace(moe, fused_mc2_level=moe.megamoe_geometry.value.base.effective_enable_fused_mc2),
        ))
    return _attach_absorbed_structure_groups(ops, removed_ids, target_id, mega_op)

DISPATCH_FFN_COMBINE_ENTRY = "torch_npu.npu_moe_distribute_dispatch_ffn_combine"
MEGAMOE_ABI = cann_symbols.MegaMoe
MEGAMOE_ENTRY = "cann_ops_transformer.ops.mega_moe"
_DISPATCH_FFN_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="csrc/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h",
    source_sha256="b22b033d36406958bdf87de1489d207377836b0dfbfbc17148743952ddd35094",
)


def _fused_mc2_identity(weight_dtype: str, fused_level: int) -> tuple[str, str, str]:
    level = int(fused_level or _FUSED_MC2_MODE_DISPATCH)
    if level == FUSED_MC2_SHARED_MODE and weight_dtype.strip().lower() != "int8":
        raise ModelingError("arch22_megamoe_shared_requires_int8")
    w_fmt = str(weight_dtype).strip().lower()
    if w_fmt in {"bf16", "bfloat16"}:
        return "dispatch_ffn_combine", DISPATCH_FFN_COMBINE_ENTRY, DISPATCH_FFN_COMBINE_BF16
    if level in {FUSED_MC2_ROUTED_MODE, FUSED_MC2_SHARED_MODE}:
        return MEGAMOE_ABI, MEGAMOE_ENTRY, MEGAMOE_ABI
    is_w4 = w_fmt in _INT4_WEIGHT_FORMATS
    public_name = "dispatch_ffn_combine_w4_a8" if is_w4 else "dispatch_ffn_combine"
    symbol = DISPATCH_FFN_COMBINE_W4A8_ABI if is_w4 else DISPATCH_FFN_COMBINE_ABI
    return public_name, DISPATCH_FFN_COMBINE_ENTRY, symbol


def fused_mc2_native_binding(weight_dtype: str = "int8", *, fused_level: int = _FUSED_MC2_MODE_DISPATCH) -> JsonObject:
    """Resolve the exact Arch22 (A3) fused MoE MC2 public identity and ACLNN symbol."""
    public_name, entry, symbol = _fused_mc2_identity(weight_dtype, fused_level)
    return {
        "public_name": public_name,
        "api": {"namespace": CANN_CALL_NAMESPACE, "entry": entry, "aclnn_symbol": symbol},
        "source": {key: value for key, value in _DISPATCH_FFN_SOURCE.to_dict().items()},
        "execution_core": "mix",
    }


def _bind_arch22_fused_mc2_op(
    item: OpSpec, fused_level: int, weight_dtype: str, *, experts: int, ep: int,
) -> OpSpec:
    """Bind the admitted Arch22 identity on the new frame before replacing its members."""
    public_name, entry, symbol = _fused_mc2_identity(weight_dtype, fused_level)
    bf16 = symbol == DISPATCH_FFN_COMBINE_BF16
    native_source = CANN_MEGAMOE_SOURCE if fused_level >= FUSED_MC2_ROUTED_MODE else DeclarationSource(
        name=public_name, repository=_DISPATCH_FFN_SOURCE.repository,
        path=_DISPATCH_FFN_SOURCE.relative_path, revision=_DISPATCH_FFN_SOURCE.revision,
        sha256=_DISPATCH_FFN_SOURCE.source_sha256,
    )
    is_w4 = str(weight_dtype).strip().lower() in _INT4_WEIGHT_FORMATS
    local_experts = max(1, int(experts) // max(1, int(ep))) if int(experts or 0) > 0 else 1
    moe = item.execution.moe
    geo = moe.megamoe_geometry.value
    routed_float = max(0.0, geo.routed_rows)
    routed_int = max(1, round(routed_float)) if routed_float > 0.0 else 0
    q_rows, rem_rows = divmod(routed_int, local_experts)
    group_rows = tuple(q_rows + (1 if idx < rem_rows else 0) for idx in range(local_experts))
    act = item.execution.pointwise.activation.value_or("swiglu").lower()
    inter_raw = geo.intermediate
    op_vector_ops = float(item.vector_ops)
    g1_msd, g2_msd = geo.gmm1_msd_w4a8, geo.gmm2_msd_w4a8
    newly_enabled_w4 = is_w4 and not (g1_msd or g2_msd)
    if newly_enabled_w4:
        g1_msd = g2_msd = True
    hidden_dim = geo.base.width.value_or(0)
    gmm2_in_dim = _gmm2_in_dim(inter_raw, act) if inter_raw > 0 else 0
    up_cols = gmm2_in_dim if act in _ELEMENTWISE_ACTIVATIONS else 2 * inter_raw
    routed_dtype = DTypeCode.BF16 if bf16 else DTypeCode.INT8
    up_work = 2.0 * routed_int * hidden_dim * up_cols
    down_work = 2.0 * routed_int * hidden_dim * gmm2_in_dim
    if fused_level == _FUSED_MC2_MODE_DISPATCH:
        matrix_flops = tuple(
            DTypeFlops(DTypeCode(dtype), amount) for dtype, amount in _merge_matrix_flops_entries(
                (DTypeCode.INT4 if g1_msd else routed_dtype, up_work * (1 + g1_msd)),
                (DTypeCode.INT4 if g2_msd else routed_dtype, down_work * (1 + g2_msd)),
            ).items()
        )
        logical = up_work + down_work
    else:
        matrix_flops = item.matrix_flops_typed
        logical = item.execution.token_work.logical_flops.value_or(item.flops)
    if g1_msd or g2_msd:
        op_vector_ops += routed_float * MSD_INT4_PASSES * (
            (hidden_dim if g1_msd else 0) + (gmm2_in_dim if g2_msd else 0)
        )
        if newly_enabled_w4:
            op_vector_ops += routed_float * (MSD_INT4_PASSES * inter_raw + hidden_dim) * MSD_MERGE_OPS_PER_ELEM
    geometry = replace(
        geo,
        base=replace(geo.base, effective_enable_fused_mc2=Slot.of(fused_level), physical_rows=Slot.of(routed_int)),
        routed_rows=float(routed_int),
        intermediate=gmm2_in_dim if act in _ELEMENTWISE_ACTIVATIONS else inter_raw,
        gmm1_msd_w4a8=g1_msd, gmm2_msd_w4a8=g2_msd,
    )
    lowering = replace(
        item.execution.lowering, native_kind=Slot.of(SymbolName(public_name)),
        aclnn_symbol=Slot.of(SymbolName(symbol)), native_source=Slot.of(native_source),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(symbol) if bf16 else EMPTY_SLOT,
            caller=Slot.of(entry), source=Slot.of(native_source), native_kinds=(public_name,),
        )),
    )
    quant = replace(
        item.quant, dtype_a=Slot.of(DTypeCode.BF16), dtype_b=Slot.of(DTypeCode.BF16),
        compute_dtype=Slot.of(DTypeCode.BF16), weight_format=Slot.of("bf16"),
    ) if bf16 else replace(
        item.quant, input_format=Slot.of("int8"), dtype_a=Slot.of(DTypeCode.INT8),
        dtype_b=Slot.of(DTypeCode.INT4 if is_w4 else DTypeCode.INT8),
        compute_format=Slot.of(op_enums.parse_numeric_format("int4" if g1_msd and g2_msd else "int8")),
        linear_method=Slot.of("w4a8") if is_w4 else item.quant.linear_method,
    )
    return replace(
        item, recipe="mega_moe", flops=sum(term.flops for term in matrix_flops), matrix_flops_typed=matrix_flops,
        vector_ops=op_vector_ops, quant=quant,
        ports=item.ports if bf16 else replace(item.ports, layout_b=Slot.of("FRACTAL_NZ")),
        sharding=replace(item.sharding, group_rows=group_rows),
        execution=replace(
            item.execution, lowering=lowering,
            moe=replace(moe, fused_mc2_level=Slot.of(fused_level), megamoe_geometry=Slot.of(geometry)),
            token_work=replace(item.execution.token_work, expected_rows=Slot.of(float(routed_int)),
                               logical_flops=Slot.of(logical)),
        ),
    )
