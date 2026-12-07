# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5C2 regressions at the logical IR to sealed ABI boundary."""

from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, SourceLogicalAbi
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, ResolvedStepEnvironment
from mindie_agent.sim.ir.bindings import ResolvedAbiCapability
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.abi import AbiQueryKey, ModelScope, OperandPortSig
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

pytestmark = pytest.mark.tier0

_DECODE = StepRequest("decode", 1, 256, 4, scope="model")
_A2_OPTIONS: dict[str, str | int | bool] = {
    "dp": 2, "tp": 2, "ep": 4, "quant": "bf16", "layers": 1,
    "moe_comm_mode": "allgather", "sp": True,
    "graph_capture_mode": "decode_only_graph_capture",
    "concurrency": 4, "prompt_tokens": 256, "output_tokens": 32,
}


@pytest.fixture(scope="module")
def a2() -> ResolvedStepEnvironment:
    case = compose_case("qwen3-30b-a3b", "Ascend910B4", options=_A2_OPTIONS)
    return CanonicalOriginSpine(case).resolve_environment(_DECODE)


@pytest.fixture(scope="module")
def a3() -> ResolvedStepEnvironment:
    case = compose_case("qwen3-30b-a3b", "Ascend910_9362", options={"quant": "w8a8", "layers": 1})
    return CanonicalOriginSpine(case).resolve_environment(_DECODE)


def _port(role: str, dtype: str, shape: tuple[int, ...], *, mode: str = "none") -> OperandPortSig:
    return OperandPortSig.create(role, dtype, "ND", False, shape, mode, (), "none", ())


def _query(
    env: ResolvedStepEnvironment, abi_id: str, operands: tuple[OperandPortSig, ...],
    outputs: tuple[OperandPortSig, ...],
) -> AbiQueryKey:
    return AbiQueryKey.create(
        soc_arch=env.hardware.soc_arch, sku_id=env.hardware.canonical_sku,
        abi_id=abi_id, graph_motif=abi_id, model_scope="target", draft_quant_mode="none",
        pr_track="shipping", operands=operands, outputs=outputs, rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(),
        has_bias=False, has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0,
        top_k=0, moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="bf16", has_kpool_indexer=False, dcp_size=1,
        is_act_and_mul=False, enabled_stack_passes=frozenset(), stack_or_cann_version="9.3.0",
    )


def _resolve(env: ResolvedStepEnvironment, node: LogicalOpNode, query: AbiQueryKey) -> ResolvedAbiCapability:
    return DefaultAbiCapabilityResolver().resolve_abi(
        logical_op=node, hw=env.hardware, cann_abi_snapshot=env.abi_snapshot,
        stack_policy=env.stack_policy, quant_binding=env.checkpoint_quant.layer_bindings[0],
        requested_layout="ND", abi_query=Slot.of(query),
    )


def test_a2_dp2_tp2_ep4_decode_gathers_eight_rows() -> None:
    case = compose_case("qwen3-30b-a3b", "Ascend910B4", options=_A2_OPTIONS)
    result = evaluate_step(case, _DECODE)
    assert isinstance(result, OriginStepEvaluation)
    gather = next(op for _, ops in result.physical_plan.kernels_by_rank for op in ops
                  if op.occurrence_key[-1] == "s0.l0.moe_hidden_gather")
    assert gather.hccl_group.value.ranks == (0, 1, 2, 3)
    assert gather.abi_binding.aclnn_symbol == "HcclAllGather"
    assert gather.output_ports[0].logical_shape == (8, 2048)


@pytest.mark.parametrize(("kind", "symbol"), [("allgather", "HcclAllGather"), ("reduce_scatter", "HcclReduceScatter")])
@pytest.mark.parametrize(("rank_membership", "group_id", "group_width"), [
    ((), "ep:0,1,2,3", 4),
    ((0, 1), "ep:0,1,2,3", 4),
    ((0, 1, 2, 3), "none", 1),
], ids=["communicator-width", "stale-logical-ranks", "logical-ranks-only"])
def test_a2_collective_shape_follows_actual_group(
    a2: ResolvedStepEnvironment, kind: Literal["allgather", "reduce_scatter"],
    symbol: str, rank_membership: tuple[int, ...], group_id: str, group_width: int,
) -> None:
    node = LogicalOpNode(
        f"s0.l0.moe_ep_{kind}", kind, 0, "decode", (), (), (), (), "moe",
        semantics=Slot.of(CollectiveSemantics(kind, "ep", rank_membership)),
        logical_attrs=LogicalOpAttributes(group_axis=Slot.of(AxisName("ep"))),
    )
    rows = (2, 8) if kind == "allgather" else (8, 2)
    source = _port("x", "bf16", (rows[0], 2048), mode="dense")
    output = _port("y", "bf16", (rows[1], 2048))
    # The ABI call carried the TP world size while the communicator spans four ranks.
    query = replace(_query(a2, kind, (source,), (output,)), rank_placement="hccs_single_node",
                    world_size=2, comm_group_id=group_id, comm_domain_width=group_width)
    assert _resolve(a2, node, query).aclnn_symbol == symbol

    bad_source, bad_output = (
        (source, replace(output, shape=(4, 2048))) if kind == "allgather"
        else (replace(source, shape=(4, 2048)), output)
    )
    with pytest.raises(UnmodeledCapabilityError, match="shape_mismatch"):
        _resolve(a2, node, replace(query, operands=(bad_source,), outputs=(bad_output,)))


@pytest.mark.parametrize(("dp", "ep", "proposals"), [
    (2, 4, 0), (4, 8, 0), (2, 4, 3), (2, 4, 7),
], ids=["ep4", "ep8", "mtp-spec3", "mtp-spec7"])
def test_a3_w4a8_mla_absorption_uses_dense_kv_b_slices(dp: int, ep: int, proposals: int) -> None:
    options: dict[str, str | int | float | bool] = {
        "dp": dp, "tp": 2, "ep": ep, "quant": "w4a8", "layers": 4,
        "enable_force_eplb": True, "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": ep, "prompt_tokens": 256, "output_tokens": 32,
    }
    if proposals:
        options.update(spec_method="mtp", mtp_proposal_tokens=proposals, mtp_acceptance_length=2.0)
    case = compose_case("deepseek-v3.2", "Ascend910_9362", options=options)
    result = evaluate_step(case, StepRequest("decode", proposals + 1, 256, ep, scope="model"))
    assert isinstance(result, OriginStepEvaluation)
    projections = [op for _, ops in result.physical_plan.kernels_by_rank for op in ops
                   if op.occurrence_key[-1].endswith((".q_absorb", ".v_expand"))]
    assert {op.occurrence_key[-1].rsplit(".", 1)[-1] for op in projections} == {"q_absorb", "v_expand"}
    assert any(op.occurrence_key[-1].startswith("draft") for op in projections) == bool(proposals)
    for op in projections:
        assert op.abi_binding.abi_id == "torch_npu.npu_transpose_batchmatmul"
        assert tuple(port.dtype for port in op.input_ports) == ("bf16", "bf16")
        assert tuple(port.dtype for port in op.output_ports) == ("bf16",)


def test_a3_pipeline_mtp_sends_packed_int64_proposal_ids() -> None:
    proposals, concurrency = 3, 4
    case = compose_case("deepseek-v3.2", "Ascend910_9362", options={
        "dp": 2, "tp": 4, "ep": 8, "pp": 2, "quant": "w8a8", "layers": 4,
        "graph_capture_mode": "decode_only_graph_capture",
        "spec_method": "mtp", "mtp_proposal_tokens": proposals, "mtp_acceptance_length": 2.0,
        "concurrency": concurrency, "prompt_tokens": 512, "output_tokens": 32,
    })
    result = evaluate_step(case, StepRequest("decode", proposals + 1, 512, concurrency, scope="model"))
    assert isinstance(result, OriginStepEvaluation)
    transfers = [op for _, ops in result.physical_plan.kernels_by_rank for op in ops
                 if op.occurrence_key[-1] == "draft_proposal_transfer"]
    assert transfers
    for op in transfers:
        assert op.abi_binding.abi_id == "hcom_send_"
        assert op.abi_binding.upstream_source_ref.startswith("cann/hccl@")
        assert len(op.hccl_group.value.ranks) == 2
        (received,) = op.output_ports
        assert received.dtype == "int64"
        assert received.logical_shape == (concurrency * proposals,)


def test_a3_w4a8_q_a_uses_quant_matmul_v5_nz_weight(a3: ResolvedStepEnvironment) -> None:
    node = LogicalOpNode(
        "s0.l0.q_a", "gemm", 0, "decode", (), (), (), (), "attention",
        logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("q_a"),
                                          abi=Slot.of(SourceLogicalAbi(linear_method=Slot.of("w4a8")))),
    )
    activation = replace(_port("x1", "int8", (4, 7168), mode="per_token_int8"), scale_dtype="fp32", scale_shape=(4,))
    weight = replace(_port("x2", "int4", (1536, 7168), mode="w4a8_int"), scale_dtype="fp32", transposed=True)
    query = _query(a3, "gemm", (activation, weight), (_port("y", "bf16", (4, 1536)),))

    abi = _resolve(a3, node, query)
    assert abi.abi_id == symbols.QuantMatmulV4
    assert abi.aclnn_symbol == symbols.QuantMatmulV5
    bad_weight = replace(weight, scale_dtype="fp16")
    with pytest.raises(UnmodeledCapabilityError, match="operand_tuple_mismatch:a3_cann_quant_matmul_v5"):
        _resolve(a3, node, replace(query, operands=(activation, bad_weight)))


def test_a3_w8a8_pack_orders_scale_and_inverse_outputs_by_role(a3: ResolvedStepEnvironment) -> None:
    node = LogicalOpNode(
        "s0.l0.pack", "routing", 0, "decode", (), (), (), (), "moe",
        logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("route_pack")),
    )
    activation = _port("x", "bf16", (4, 2048), mode="dense")
    ids = _port("expert_idx", "int32", (4, 8), mode="dense")
    packed = _port("expanded_x", "bf16", (32, 2048))
    inverse = _port("expanded_row_idx", "int32", (32,))
    scales = _port("activation_scales", "fp32", (32,))
    query = _query(a3, symbols.MoeInitRoutingV3, (activation, ids), (packed, inverse, scales))

    assert _resolve(a3, node, query).aclnn_symbol == symbols.MoeInitRoutingV3
    bad_scales = replace(scales, dtype="int32")
    with pytest.raises(UnmodeledCapabilityError, match="output_tuple_mismatch:a3_cann_moe_init_routing_v3"):
        _resolve(a3, node, replace(query, outputs=(packed, inverse, bad_scales)))


def test_a3_int8_routing_payload_requires_a_sealed_int8_output_tuple(a3: ResolvedStepEnvironment) -> None:
    node = LogicalOpNode(
        "s0.l0.pack", "routing", 0, "decode", (), (), (), (), "moe",
        logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("moe_init_routing_v3")),
    )
    activation = _port("x", "bf16", (8, 2048), mode="dense")
    ids = _port("expert_idx", "int32", (8, 8), mode="dense")
    packed = replace(_port("expanded_x", "int8", (19, 2048), mode="absorbed_dispatch_expert_input"),
                     scale_dtype="fp32", scale_shape=(64,))
    indices = _port("expanded_row_idx", "int32", (64,))
    counts = _port("expert_tokens_count", "int64", (128,))
    query = replace(_query(a3, symbols.MoeInitRoutingV3, (activation, ids), (packed, indices, counts)),
                    dispatch_quant_mode=1)

    with pytest.raises(UnmodeledCapabilityError, match="output_tuple_mismatch:a3_cann_moe_init_routing_v3"):
        _resolve(a3, node, query)


@pytest.mark.parametrize(("prefix", "role", "scope"), [("", "decode", "target"), ("draft0.", "draft", "draft")])
def test_route_normalize_uses_div_for_backbone_and_mtp_draft(
    a3: ResolvedStepEnvironment, prefix: str, role: LogicalRole, scope: ModelScope,
) -> None:
    node = LogicalOpNode(
        f"{prefix}s0.l0.route_normalize", "elementwise", 0, role, (), (), (), (), "moe",
        logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("route_normalize")),
    )
    scores = _port("weights", "fp32", (8, 8))
    query = replace(_query(a3, "elementwise", (scores,), (replace(scores, role="output"),)), model_scope=scope)

    assert _resolve(a3, node, query).aclnn_symbol == symbols.Div
    with pytest.raises(UnmodeledCapabilityError, match="operand_tuple_mismatch:a3_cann_div"):
        _resolve(a3, node, replace(query, operands=(replace(scores, dtype="int32"),)))
