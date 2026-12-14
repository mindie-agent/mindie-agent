# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract a complete connected expert SSA graph into a native fused MC2 call."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE as DISPATCH_FFN_COMBINE_ABI,
)
from mindie_agent.contracts.abi_registry.hccl_mc2 import DISPATCH_FFN_COMBINE_BF16
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE_W4A8 as DISPATCH_FFN_COMBINE_W4A8_ABI,
)
from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import op_contracts, op_domain_contracts, op_enums, op_execution_contracts
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.graph_rewriter import PortRef
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_extended_contracts import TransportExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef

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
SHIPPING_SUPPORTED_ACTIVATIONS = frozenset({"swiglu", "silu", "gelu", "swigluoai"})
EXTENDED_ABI_ACTIVATIONS = frozenset({"swiglustep", "swiglu_clamped", "situglu", "situ", "gelu_tanh", "geglu"})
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
BF16_BYTES = 2
FP32_BYTES = 4
INT32_BYTES = 4
MX_GROUP_SIZE = 32
MX_QUANT_OPS_PER_ELEM = 4
SWIGLU_OPS_PER_ELEM = 5
OAI_SWIGLU_OPS_PER_ELEM = 8
SITUGLU_OPS_PER_ELEM = 7
COMBINE_REDUCE_OPS_PER_ELEM = 2
_FP4_PAYLOAD_FORMATS = frozenset({"fp4_e2m1", "mxfp4", "mx_fp4", "mxfp4_e2m1"})
_FLOAT_PAYLOAD_FORMATS = frozenset({"bf16", "fp16", "fp32"})
_FLOAT_DTYPE_NAMES = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
DISPATCH_FFN_COMBINE_ENTRY = "torch_npu.npu_moe_distribute_dispatch_ffn_combine"
MEGAMOE_ABI, MEGAMOE_ENTRY = cann_symbols.MegaMoe, "cann_ops_transformer.ops.mega_moe"

CANN_MEGAMOE_SOURCE = op_domain_contracts.DeclarationSource(
    name=NATIVE_KIND, repository=_MEGAMOE_PROVIDER, revision="1.0.0",
    path="cann_ops_transformer/ops/mc2/mega_moe/mega_moe.py",
    sha256="a273a05f54da16dc657a507d1cc8022cc7b2b99cbbfbca235a7f3ca916bee34d",
)
UPSTREAM_MEGAMOE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend", revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py",
    source_sha256="7882f9d0847e0303c78f2b216cfc50da9d3d062d6bd6f0cd22c94d1c7e78af0e",
).to_declaration("MegaMoe caller")
PR22333_SITUGLU_SOURCE = replace(UPSTREAM_MEGAMOE_SOURCE, revision="a45c664d76")
_DISPATCH_FFN_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend", revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="csrc/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h",
    source_sha256="b22b033d36406958bdf87de1489d207377836b0dfbfbc17148743952ddd35094",
)


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _gmm2_in_dim(inter: int, activation: str) -> int:
    return 2 * inter if str(activation or "").lower() in _ELEMENTWISE_ACTIVATIONS else inter


def _activation_format(quant: op_contracts.OpQuantContract) -> str:
    return quant.activation_format.value.value if quant.activation_format.present else quant.input_format.text_or("")


def _mesh_axis(raw: str) -> MeshAxisName:
    match raw:
        case ("world" | "external_dp" | "dp" | "pp" | "cp" | "pcp" | "dcp"
              | "tp" | "ep" | "local_tp" | "expert_tp" | "expert_dp" | "replicated" | "custom_subgroup"):
            return raw
        case "etp":
            return "expert_tp"
        case _:
            return "ep"


def _is_w4a8_msd(quant: op_contracts.OpQuantContract) -> bool:
    return _activation_format(quant).lower() == "int8" and quant.weight_format.text_or("").lower() in _INT4_WEIGHT_FORMATS


def allow_abi_extension(runtime: Software | None) -> bool:
    """Return True iff canonical ``stack_track`` is ``target``."""
    if runtime is None:
        return False
    raw_track = (
        runtime.stack_context.stack_track
        if runtime.stack_context.stack_track
        else (runtime.spine_contract.value.stack_track if runtime.spine_contract.present else "")
    )
    track = raw_track.strip().lower()
    if track and track not in {"eager", "shipping", "proposed", "target"}:
        raise ModelingError(f"megamoe_invalid_stack_track:{track!r}")
    return track == "target"


def _payload_dtype(quant: op_contracts.OpQuantContract) -> str:
    act = (_activation_format(quant) or quant.compute_format.text_or("")).lower()
    if act in _FP4_PAYLOAD_FORMATS:
        return "fp4_e2m1"
    if act == "int8":
        return "int8"
    return act if act in _FLOAT_PAYLOAD_FORMATS else "fp8_e4m3"


def _folded_oai_activation_semantics_logical(act_chain: Sequence[LogicalOpNode]) -> Slot[NormPointwiseSemantics]:
    scalars = {"gate_clamp": 0.0, "gate_muls": 1.0, "up_add": 0.0}
    for step in act_chain:
        sem = step.semantics.value if step.semantics.present else None
        if isinstance(sem, VectorSemantics):
            for term in sem.terms:
                if term.result in scalars and len(term.operands) >= 2 and isinstance(term.operands[1], (int, float)):
                    scalars[term.result] = float(term.operands[1])
    if scalars["gate_clamp"] <= 0.0:
        return EMPTY_SLOT
    return Slot.of(NormPointwiseSemantics(
        op_kind="pointwise", eps=EMPTY_SLOT, gamma_offset=0.0, has_weight=False, has_norm_bias=False,
        residual_order="none", gated_norm_order="none", variance_reduction=EMPTY_SLOT,
        activation=ActivationScalarSpec("clipped_swiglu", alpha=scalars["gate_muls"], beta=scalars["up_add"], clamp_limit=Slot.of(scalars["gate_clamp"])),
        cast_spec=EMPTY_SLOT,
    ))


def _matrix_mxfp_eligible(quant: op_contracts.OpQuantContract) -> bool:
    comp, wfmt, afmt = quant.compute_format.text_or("").lower(), quant.weight_format.text_or("").lower(), _activation_format(quant).lower()
    if wfmt in _FLOAT_DTYPE_NAMES or afmt in _FLOAT_DTYPE_NAMES:
        return False
    mx_act = quant.activation_group_size.value_or(0) == MX_GROUP_SIZE and quant.activation_scale_format.text_or("") in {"fp8_e8m0", "e8m0"}
    return mx_act and (comp in {"fp8_e4m3", "mxfp4", "fp4_e2m1"} or wfmt in {"mxfp8", "mxfp4", "fp8_e4m3", "fp4_e2m1"})


def _matrix_int8_eligible(quant: op_contracts.OpQuantContract) -> bool:
    return _activation_format(quant).lower() == "int8" and quant.weight_format.text_or("").lower() in {"int8", "int4", "w4a8"}


def _matrix_bf16_eligible(quant: op_contracts.OpQuantContract) -> bool:
    return (
        _activation_format(quant) == quant.weight_format.text_or("") == quant.output_format.text_or("") == quant.compute_format.text_or("") == "bf16"
        and quant.linear_method.text_or("") == "dense"
        and not (quant.activation_scale_format.present or quant.weight_scale_format.present)
    )


def _shared_expert_fusable_logical(
    *, sh_nodes: Sequence[LogicalOpNode], sh_up: LogicalOpNode | None, sh_down: LogicalOpNode | None,
    join_node: LogicalOpNode | None, unpack_id: str, tokens: int, width: int, act_kind: str,
    shared_precision_compatible: bool,
) -> tuple[bool, int]:
    if not (shared_precision_compatible and sh_nodes and sh_up is not None and sh_down is not None and join_node is not None):
        return False, 0
    if len(join_node.data_deps) != 2 or unpack_id not in join_node.data_deps or sh_down.op_id not in join_node.data_deps:
        return False, 0
    if any(fr.node_has_collective(n) or n.semantic_kind in _SHARED_COLLECTIVE_FAMILIES for n in sh_nodes):
        return False, 0
    up_sh, down_sh = fr.node_matrix_shape(sh_up), fr.node_matrix_shape(sh_down)
    if len(up_sh) != _GEMM_SHAPE_RANK or len(down_sh) != _GEMM_SHAPE_RANK:
        return False, 0
    if int(up_sh[0]) != int(tokens) or int(down_sh[0]) != int(tokens) or int(up_sh[2]) != int(width) or int(down_sh[1]) != int(width):
        return False, 0
    sh_up_n, sh_down_k = int(up_sh[1]), int(down_sh[2])
    if sh_up_n < 2 or sh_up_n % 2 != 0 or sh_down_k != (sh_up_n if act_kind in _ELEMENTWISE_ACTIVATIONS else sh_up_n // 2):
        return False, 0
    return True, sh_up_n // 2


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
    return ("dispatch_ffn_combine_w4_a8" if is_w4 else "dispatch_ffn_combine"), DISPATCH_FFN_COMBINE_ENTRY, (DISPATCH_FFN_COMBINE_W4A8_ABI if is_w4 else DISPATCH_FFN_COMBINE_ABI)


def fused_mc2_native_binding(weight_dtype: str = "int8", *, fused_level: int = _FUSED_MC2_MODE_DISPATCH) -> JsonObject:
    """Resolve the exact Arch22 (A3) fused MoE MC2 public identity and ACLNN symbol."""
    public_name, entry, symbol = _fused_mc2_identity(weight_dtype, fused_level)
    return {
        "public_name": public_name,
        "api": {"namespace": CANN_CALL_NAMESPACE, "entry": entry, "aclnn_symbol": symbol},
        "source": dict(_DISPATCH_FFN_SOURCE.to_dict()),
        "execution_core": "mix",
    }


def make_op_logical(
    *, op_id: str, deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0, requests: tuple[str, ...] = (),
    phase: str = "decode", tokens: int, hidden: int, moe_inter: int, top_k: int, routed_rows: float,
    enable_fused_mc2: int = 2, ep: int = 1, activation: str = "swiglu", compute_dtype: str = "fp8_e4m3",
    output_dtype: str = "bf16", dispatch_link_bytes: float = 0.0, combine_link_bytes: float = 0.0,
    group_axis: str = "ep", collective: Slot[CollectiveKind] = _DEFAULT_COLLECTIVE,
    dispatch_peer_traffic: Slot[op_contracts.PeerTraffic] = EMPTY_SLOT,
    combine_peer_traffic: Slot[op_contracts.PeerTraffic] = EMPTY_SLOT,
    source_stage: int | None = None, peer_volume_basis: str | None = None, shared_inter: int = 0,
    gmm1_msd_w4a8: bool = False, gmm2_msd_w4a8: bool = False, allow_abi_extension: bool = False,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, routing: Slot[RoutingRealizationContract] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Construct a pure SSA ``LogicalOpNode`` for fused dispatch+FFN+combine MC2."""
    act = str(activation or "swiglu").strip().lower()
    if act not in (ALL_ACTIVATIONS if allow_abi_extension else SUPPORTED_ACTIVATIONS):
        raise ModelingError(f"megamoe_arch35_unsupported_activation:{act}")
    mc2_mode = int(enable_fused_mc2)
    if mc2_mode not in SUPPORTED_FUSED_MC2_MODES:
        raise ModelingError(f"megamoe_arch35_unsupported_fused_mc2:{mc2_mode}")
    tok, width, inter, k_sel = max(0, int(tokens)), max(1, int(hidden)), max(1, int(moe_inter)), max(1, int(top_k))
    r_rows, shape = max(0.0, float(routed_rows)), (tok, width)
    sh_inter = int(shared_inter) if mc2_mode == FUSED_MC2_SHARED_MODE else 0
    gmm2_in, sh_gmm2_in = _gmm2_in_dim(inter, act), (_gmm2_in_dim(sh_inter, act) if sh_inter > 0 else 0)
    total_flops = 2.0 * r_rows * width * (2 * inter + gmm2_in) + (2.0 * tok * width * (2 * sh_inter + sh_gmm2_in) if sh_inter > 0 else 0.0)
    has_ep_comm, ep_axis = (mc2_mode >= FUSED_MC2_ROUTED_MODE and int(ep) > 1), AxisName(group_axis or "ep")
    if has_ep_comm and peer_volume_basis == "group_mean" and not routing.present:
        if not dispatch_peer_traffic.present:
            dispatch_peer_traffic = Slot.of(op_contracts.PeerTraffic(model=Slot.of("uniform_peers"), source_bytes=(dispatch_link_bytes,) * ep))
        if not combine_peer_traffic.present:
            combine_peer_traffic = Slot.of(op_contracts.PeerTraffic(model=Slot.of("uniform_peers"), source_bytes=(combine_link_bytes,) * ep))
    geometry = op_contracts.FusedExpertTransportGeometry(
        base=op_domain_contracts.MoeTransportGeometry(
            kind=Slot.of("fused_dispatch_ffn_combine"), logical_rows=Slot.of(tok), width=Slot.of(width),
            top_k=Slot.of(k_sel), world_size=Slot.of(max(1, ep)), effective_enable_fused_mc2=Slot.of(mc2_mode),
        ),
        intermediate=inter, shared_intermediate=sh_inter, routed_rows=r_rows,
        dispatch_link_bytes=dispatch_link_bytes, combine_link_bytes=combine_link_bytes,
        dispatch_traffic=dispatch_peer_traffic, combine_traffic=combine_peer_traffic,
        gmm1_msd_w4a8=bool(gmm1_msd_w4a8), gmm2_msd_w4a8=bool(gmm2_msd_w4a8),
        abi_variant_extension=act not in SUPPORTED_ACTIVATIONS,
    )
    out_dt = parse_dtype_code(output_dtype)
    builder = LogicalGraphBuilder(layer_idx=layer, role=_ssa_role(phase), stage=stage, requests=requests)
    x_val = builder.input("x", shape, out_dt, producer=NodeId(deps[0]) if deps else None)
    builder.moe_transport(
        x_val, kind="megamoe", axis=_mesh_axis(ep_axis.value), world_size=max(1, ep) if has_ep_comm else 1,
        stage="fused_dispatch_ffn_combine", output_dtype=Slot.of(out_dt), family=Slot.of(OpFamilyId("grouped_gemm")),
        megamoe_geometry=Slot.of(geometry), routing=routing, ungated=act in _ELEMENTWISE_ACTIVATIONS,
        mode_one=mc2_mode == _FUSED_MC2_MODE_DISPATCH, name=op_id,
    )
    node = builder.nodes[-1]
    return replace(
        node, data_deps=deps, source_boundary="kernel", semantics=semantics,
        quant=op_contracts.OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
            compute_format=Slot.of(op_enums.parse_numeric_format(compute_dtype)),
        ),
        sharding=op_contracts.OpShardingContract(
            group_axis=Slot.of(ep_axis) if has_ep_comm else EMPTY_SLOT,
            comm_axis=Slot.of(ep_axis) if has_ep_comm else EMPTY_SLOT,
            comm_group_size=Slot.of(max(1, ep)) if has_ep_comm else EMPTY_SLOT,
            source_stage=Slot.of(source_stage) if source_stage is not None else EMPTY_SLOT,
            collective=collective if has_ep_comm else EMPTY_SLOT,
        ),
        ports=replace(node.ports, input_bindings=EMPTY_SLOT),
        execution=op_execution_contracts.OpExecutionContract(
            lowering=op_execution_contracts.OpLoweringContract(
                native_kind=Slot.of(SymbolName(NATIVE_KIND)), aclnn_symbol=Slot.of(SymbolName(NATIVE_KIND)),
                native_source=Slot.of(CANN_MEGAMOE_SOURCE),
                source=Slot.of(PR22333_SITUGLU_SOURCE if act in {"situglu", "situ"} else UPSTREAM_MEGAMOE_SOURCE),
                native_call=Slot.of(op_domain_contracts.NativeCallDeclaration(caller=Slot.of(MEGAMOE_ENTRY), native_kinds=(NATIVE_KIND,), source=Slot.of(CANN_MEGAMOE_SOURCE))),
                execution_core=Slot.of("mix"),
            ),
            moe=op_execution_contracts.OpMoeContract(megamoe_geometry=Slot.of(geometry), routing_realization=routing),
            transport=Slot.of(TransportExecutionDeclaration(peer_volume_basis=Slot.of(op_enums.parse_moe_routing_basis(peer_volume_basis)))) if peer_volume_basis else EMPTY_SLOT,
            pointwise=op_execution_contracts.OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(act))),
            token_work=op_execution_contracts.OpTokenWorkContract(expected_rows=Slot.of(r_rows), logical_flops=Slot.of(total_flops) if (gmm1_msd_w4a8 or gmm2_msd_w4a8) else EMPTY_SLOT),
        ),
    )


def _bind_arch22_fused_mc2_logical(node: LogicalOpNode, fused_level: int, weight_dtype: str, *, experts: int, ep: int) -> LogicalOpNode:
    public_name, entry, symbol = _fused_mc2_identity(weight_dtype, fused_level)
    bf16 = symbol == DISPATCH_FFN_COMBINE_BF16
    native_src = CANN_MEGAMOE_SOURCE if fused_level >= FUSED_MC2_ROUTED_MODE else op_domain_contracts.DeclarationSource(
        name=public_name, repository=_DISPATCH_FFN_SOURCE.repository, path=_DISPATCH_FFN_SOURCE.relative_path,
        revision=_DISPATCH_FFN_SOURCE.revision, sha256=_DISPATCH_FFN_SOURCE.source_sha256,
    )
    is_w4 = str(weight_dtype).strip().lower() in _INT4_WEIGHT_FORMATS
    local_experts = max(1, int(experts) // max(1, int(ep))) if int(experts or 0) > 0 else 1
    moe = node.execution.moe
    geo = moe.megamoe_geometry.value
    routed_int = max(1, round(max(0.0, geo.routed_rows))) if geo.routed_rows > 0.0 else 0
    q_r, rem_r = divmod(routed_int, local_experts)
    group_rows = tuple(q_r + (1 if i < rem_r else 0) for i in range(local_experts))
    act = node.execution.pointwise.activation.value_or("swiglu").lower()
    inter_raw = geo.intermediate
    g1_msd, g2_msd = (True, True) if (is_w4 and not (geo.gmm1_msd_w4a8 or geo.gmm2_msd_w4a8)) else (geo.gmm1_msd_w4a8, geo.gmm2_msd_w4a8)
    hidden_dim, gmm2_in_dim = geo.base.width.value_or(0), (_gmm2_in_dim(inter_raw, act) if inter_raw > 0 else 0)
    up_cols = gmm2_in_dim if act in _ELEMENTWISE_ACTIVATIONS else 2 * inter_raw
    logical = 2.0 * routed_int * hidden_dim * (up_cols + gmm2_in_dim) if fused_level == _FUSED_MC2_MODE_DISPATCH else node.execution.token_work.logical_flops.value_or(0.0)
    geometry = replace(
        geo, base=replace(geo.base, effective_enable_fused_mc2=Slot.of(fused_level), physical_rows=Slot.of(routed_int)),
        routed_rows=float(routed_int), intermediate=gmm2_in_dim if act in _ELEMENTWISE_ACTIVATIONS else inter_raw,
        gmm1_msd_w4a8=g1_msd, gmm2_msd_w4a8=g2_msd,
    )
    lowering = replace(
        node.execution.lowering, native_kind=Slot.of(SymbolName(public_name)), aclnn_symbol=Slot.of(SymbolName(symbol)),
        native_source=Slot.of(native_src),
        native_call=Slot.of(op_domain_contracts.NativeCallDeclaration(abi_id=Slot.of(symbol) if bf16 else EMPTY_SLOT, caller=Slot.of(entry), source=Slot.of(native_src), native_kinds=(public_name,))),
    )
    quant = (
        replace(
            node.quant, dtype_a=Slot.of(DTypeCode.BF16), dtype_b=Slot.of(DTypeCode.BF16),
            compute_dtype=Slot.of(DTypeCode.BF16), weight_format=Slot.of(DTypeCode.BF16),
        )
        if bf16 else replace(
            node.quant, input_format=Slot.of(DTypeCode.INT8), dtype_a=Slot.of(DTypeCode.INT8), dtype_b=Slot.of(DTypeCode.INT4 if is_w4 else DTypeCode.INT8),
            compute_format=Slot.of(op_enums.parse_numeric_format("int4" if g1_msd and g2_msd else "int8")),
            linear_method=Slot.of("w4a8") if is_w4 else node.quant.linear_method,
        )
    )
    return replace(
        node, quant=quant, ports=node.ports if bf16 else replace(node.ports, layout_b=Slot.of("FRACTAL_NZ")),
        sharding=replace(node.sharding, group_rows=group_rows),
        execution=replace(
            node.execution, lowering=lowering,
            moe=replace(moe, fused_mc2_level=Slot.of(fused_level), megamoe_geometry=Slot.of(geometry)),
            token_work=replace(node.execution.token_work, expected_rows=Slot.of(float(routed_int)), logical_flops=Slot.of(logical) if logical else node.execution.token_work.logical_flops),
        ),
    )


def try_lower_fused_frame_logical(
    nodes: Sequence[LogicalOpNode], by_id: Mapping[str, LogicalOpNode], selected: Mapping[str, JsonValue | None],
    runtime: Software | None, prefix: str, tokens: int, width: int, top_k: int, received_assignments: float,
    ep: int, dtype: str, pack: LogicalOpNode, dispatch: LogicalOpNode, combine: LogicalOpNode, unpack: LogicalOpNode,
    pack_quant: LogicalOpNode | None, *, allow_int8_arch22: bool = False, experts: int = 0,
    dispatch_link_bytes_override: float | None = None, combine_link_bytes_override: float | None = None,
) -> tuple[LogicalOpNode, ...] | None:
    """Lower a connected MoE dispatch->GMM1->act->GMM2->combine SSA subgraph via ``ir.graph_rewriter``."""
    e_up, e_act, e_down_q, e_down = by_id.get(prefix + ".expert_up"), by_id.get(prefix + ".expert_act"), by_id.get(prefix + ".expert_down.quantize"), by_id.get(prefix + ".expert_down")
    up_q, down_q = (e_up.quant if e_up is not None else op_contracts.OpQuantContract()), (e_down.quant if e_down is not None else op_contracts.OpQuantContract())
    mxfp_ok = _matrix_mxfp_eligible(up_q) and _matrix_mxfp_eligible(down_q)
    int8_ok = allow_int8_arch22 and _matrix_int8_eligible(up_q) and _matrix_int8_eligible(down_q)
    act_chain: tuple[LogicalOpNode, ...] = ()
    if e_up is not None and e_act is not None and e_act.data_deps != (e_up.op_id,):
        sub_nodes = tuple(n for n in nodes if n.op_id.startswith(prefix + ".expert_act."))
        sub_ids = {n.op_id for n in sub_nodes}
        if sub_nodes and any(e_up.op_id in n.data_deps for n in sub_nodes) and all(d == e_up.op_id or d in sub_ids for n in sub_nodes for d in n.data_deps) and all(d in sub_ids for d in e_act.data_deps):
            act_chain = sub_nodes
    act_from_up = e_up is not None and e_act is not None and (e_act.data_deps == (e_up.op_id,) or bool(act_chain))
    direct_act = act_from_up and e_down is not None and e_down.data_deps == (e_act.op_id,) if e_act else False
    quant_act = act_from_up and e_down_q is not None and e_down is not None and e_down_q.data_deps == (e_act.op_id,) and e_down.data_deps == (e_down_q.op_id,) if e_act else False
    bf16_ok = allow_int8_arch22 and dtype == "bf16" and ep > 1 and direct_act and pack_quant is None and _matrix_bf16_eligible(up_q) and _matrix_bf16_eligible(down_q)
    if not (e_up is not None and e_down is not None and e_up.data_deps == (dispatch.op_id,) and (direct_act or quant_act) and combine.data_deps == (e_down.op_id,) and (mxfp_ok or int8_ok or bf16_ok)):
        return None
    up_sh, down_sh = fr.node_matrix_shape(e_up), fr.node_matrix_shape(e_down)
    if len(up_sh) != _GEMM_SHAPE_RANK or len(down_sh) != _GEMM_SHAPE_RANK:
        return None
    up_n, down_k = int(up_sh[1]), int(down_sh[-1])
    assert e_act is not None
    act_kind = e_act.execution.pointwise.activation.text_or(e_act.semantic_kind).lower()
    if act_kind in _ELEMENTWISE_ACTIVATIONS and (e_act.semantic_kind == "geglu" or up_n == 2 * down_k):
        act_kind = "geglu"
    algebra = e_act.semantics.value if e_act.semantics.present else None
    norm_sem = algebra if isinstance(algebra, NormPointwiseSemantics) else None
    act_limit = norm_sem.activation.clamp_limit.value_or(0.0) if norm_sem is not None else 0.0
    if norm_sem is not None and norm_sem.activation.kind == "clipped_swiglu" and (norm_sem.activation.alpha != 1.0 or norm_sem.activation.beta != 0.0):
        act_kind = "swigluoai"
    std_clamped = act_kind in {"swiglu", "silu", "swiglu_clamped"} and norm_sem is not None and norm_sem.activation.alpha == 1.0 and norm_sem.activation.beta == 0.0
    if bf16_ok and (act_kind not in {"swiglu", "silu"} or act_limit > 0.0):
        return None
    allow_ext = allow_abi_extension(runtime)
    if not allow_ext and not std_clamped and not (mxfp_ok and act_kind == "swigluoai") and (act_limit > 0.0 or act_kind not in SUPPORTED_ACTIVATIONS):
        return None
    if allow_ext and act_kind not in ALL_ACTIVATIONS:
        return None
    if std_clamped:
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
        raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(raw_level).__name__}'")
    fused_lvl = int(raw_level)
    if allow_int8_arch22:
        fused_lvl = _FUSED_MC2_MODE_DISPATCH if bf16_ok else max(_FUSED_MC2_MODE_DISPATCH, fused_lvl)
    elif fused_lvl not in {FUSED_MC2_ROUTED_MODE, FUSED_MC2_SHARED_MODE}:
        return None
    tr = dispatch.execution.transport
    has_lora = (
        runtime is not None
        and runtime.execution_overrides.lora.present
        and (
            runtime.execution_overrides.lora.value.max_loras > 0
            or runtime.execution_overrides.lora.value.active_loras > 0
        )
    )
    if (tr.present and tr.value.moe_dispatch.present and tr.value.moe_dispatch.value.has_lora) or has_lora:
        return None
    if fused_lvl == _FUSED_MC2_MODE_DISPATCH:
        if not 1 < ep <= _DISPATCH_FFN_MAX_EP or not (bf16_ok or int8_ok):
            return None
    elif not 1 < ep <= _MEGAMOE_MAX_EP or (runtime is not None and _MEGAMOE_PROVIDER not in runtime.environment_declaration.installed_providers):
        return None
    weight_dtype = up_q.weight_format.text_or("")
    if allow_int8_arch22 and not weight_dtype:
        raise ModelingError(f"fused_mc2_weight_dtype_required:{prefix}")
    sh_nodes = [n for n in nodes if n.op_id.startswith(prefix + ".shared.")]
    join_node, sh_up, sh_down = by_id.get(prefix + ".join"), by_id.get(prefix + ".shared.gate_up"), by_id.get(prefix + ".shared.down")
    sh_up_q, sh_down_q = (sh_up.quant if sh_up else op_contracts.OpQuantContract()), (sh_down.quant if sh_down else op_contracts.OpQuantContract())
    sh_compat = (mxfp_ok and _matrix_mxfp_eligible(sh_up_q) and _matrix_mxfp_eligible(sh_down_q)) or (int8_ok and all(q.weight_format.text_or("") == "int8" and _matrix_int8_eligible(q) for q in (up_q, down_q, sh_up_q, sh_down_q)))
    has_latent = by_id.get(prefix + ".latent_down") is not None or by_id.get(prefix + ".latent_up") is not None
    fuse_shared, sh_inter = (
        _shared_expert_fusable_logical(sh_nodes=sh_nodes, sh_up=sh_up, sh_down=sh_down, join_node=join_node, unpack_id=unpack.op_id, tokens=int(tokens), width=int(width), act_kind=act_kind, shared_precision_compatible=sh_compat)
        if (fused_lvl == FUSED_MC2_SHARED_MODE and not has_latent and isinstance(algebra, NormPointwiseSemantics)
            and any(n.semantics.present and isinstance(n.semantics.value, NormPointwiseSemantics) and n.semantics.value.activation == algebra.activation for n in sh_nodes))
        else (False, 0)
    )
    fuse_shared = fuse_shared and sh_inter == moe_inter
    removed_ids = {pack.op_id, dispatch.op_id, e_up.op_id, *(n.op_id for n in act_chain), e_act.op_id, e_down.op_id, combine.op_id, unpack.op_id}
    if quant_act and e_down_q is not None:
        removed_ids.add(e_down_q.op_id)
    if pack_quant is not None:
        removed_ids.add(pack_quant.op_id)
    # Routing consumes two results of TopK. A cast on the probability
    # branch does not supersede the ID operand of the dispatch.
    ids = pack.ports.topk_ids_producer
    if not ids.present:
        return None
    target_id = unpack.op_id
    mega_deps = [d for d in (*pack.data_deps, *unpack.data_deps) if d not in removed_ids]
    route_bindings: tuple[op_contracts.PortBindingRecord, ...] = (op_contracts.PortBindingRecord(ids.value, PortName("ids")),)
    if ids.value.value in unpack.data_deps:
        route_bindings += (op_contracts.PortBindingRecord(ids.value, PortName("weights")),)
    if fuse_shared:
        assert join_node is not None
        removed_ids.update(n.op_id for n in sh_nodes)
        removed_ids.add(join_node.op_id)
        target_id = join_node.op_id
        mega_deps.extend(d for n in sh_nodes for d in n.data_deps if d not in removed_ids)
    mega_deps = list(dict.fromkeys(mega_deps, True))
    if any(d in removed_ids and d != target_id for n in nodes if n.op_id not in removed_ids for d in n.data_deps) or target_id not in by_id:
        return None
    fwd, rev = dispatch.sharding, combine.sharding
    g_axis = fwd.group_axis if fwd.group_axis.present else rev.group_axis
    src_st = fwd.source_stage if fwd.source_stage.present else rev.source_stage
    p_basis = tr.value.peer_volume_basis.text_or("") if tr.present else ""
    folded_sem = _folded_oai_activation_semantics_logical(act_chain) if (act_chain and act_kind == "swigluoai" and norm_sem is None) else EMPTY_SLOT
    folded_act = replace(e_act, semantic_kind="swiglu", data_deps=(e_up.op_id,), semantics=folded_sem) if folded_sem.present else None
    folded_ids = frozenset(n.op_id for n in act_chain) if folded_act is not None else frozenset()
    mega = make_op_logical(
        op_id=target_id, deps=tuple(mega_deps), stage=unpack.stage, layer=unpack.layer_idx, requests=unpack.requests,
        phase=unpack.role, tokens=int(tokens), hidden=int(width), moe_inter=moe_inter, top_k=int(top_k),
        routed_rows=float(received_assignments), enable_fused_mc2=fused_lvl if fuse_shared else FUSED_MC2_ROUTED_MODE,
        ep=int(ep), activation=act_kind, compute_dtype=_payload_dtype(up_q), output_dtype=dtype,
        gmm1_msd_w4a8=(allow_int8_arch22 and _is_w4a8_msd(up_q)), gmm2_msd_w4a8=(allow_int8_arch22 and _is_w4a8_msd(down_q)),
        dispatch_link_bytes=derive_node_link_bytes(dispatch) if dispatch_link_bytes_override is None else dispatch_link_bytes_override,
        combine_link_bytes=derive_node_link_bytes(combine) if combine_link_bytes_override is None else combine_link_bytes_override,
        group_axis=g_axis.value.value if g_axis.present else "ep", collective=fwd.collective,
        dispatch_peer_traffic=fwd.peer_traffic, combine_peer_traffic=rev.peer_traffic,
        source_stage=src_st.value if src_st.present else None, peer_volume_basis=p_basis or None,
        shared_inter=sh_inter if fuse_shared else 0, allow_abi_extension=allow_ext,
        semantics=e_act.semantics if norm_sem is not None else folded_sem, routing=e_up.execution.moe.routing_realization,
    )
    if allow_int8_arch22:
        eff = fused_lvl if (fuse_shared or fused_lvl == _FUSED_MC2_MODE_DISPATCH) else FUSED_MC2_ROUTED_MODE
        mega = _bind_arch22_fused_mc2_logical(mega, eff, weight_dtype, experts=experts, ep=ep)
    else:
        mega = replace(mega, execution=replace(mega.execution, moe=replace(mega.execution.moe, fused_mc2_level=mega.execution.moe.megamoe_geometry.value.base.effective_enable_fused_mc2)))
    members = tuple(folded_act if (folded_act is not None and n.op_id == folded_act.op_id) else n for n in nodes if n.op_id in removed_ids and n.op_id not in folded_ids)
    groups = tuple(
        replace(g, block=Slot.of("ffn"), member_ids=(NodeId(mega.op_id),))
        for n in nodes if n.op_id in removed_ids for g in n.execution.lowering.structure_subgraphs
        if g.role.text_or("").startswith("grouped_gate_up")
    )
    low = replace(mega.execution.lowering, structure_subgraphs=groups, structure_subgraph_entries=groups, structure_subgraph_memberships=groups, structure_block=Slot.of("ffn"), structure_role=Slot.of("body")) if groups else mega.execution.lowering
    mega = replace(
        mega, contraction_members=members, ports=replace(mega.ports, topk_ids_producer=ids, input_bindings=Slot.of(route_bindings)),
        execution=replace(mega.execution, lowering=low, fusion=replace(mega.execution.fusion, fusion_semantic_ids=tuple(m.op_id for m in members))),
    )
    matched = tuple(n for n in nodes if n.op_id in removed_ids)
    target_node = by_id[target_id]
    out_map = {PortRef(NodeId(target_id), PortName(s.name)): PortRef(NodeId(target_id), PortName(mega.logical_outputs[0].name)) for s in target_node.logical_outputs}
    return fr.apply_subgraph_rewrite_logical(nodes, matched, (mega,), out_map, preserve_shape=False, preserve_dtype=False, execution_aliases={m.op_id: target_id for m in matched})
