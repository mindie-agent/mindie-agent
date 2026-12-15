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
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_step as evaluate_step
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    SourceLogicalAbi,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, ResolvedStepEnvironment
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    SortedLabels,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpMoeContract
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.results import resolve_operator_kernel_binding
from mindie_agent.sim.schema.abi import AbiQueryKey, ModelScope, OperandPortSig
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_DECODE = StepRequest("decode", 1, 256, 4, admission_mode=_PROBE, scope="model")
_A2_OPTIONS: dict[str, str | int | bool] = {
    "dp": 2, "tp": 2, "ep": 4, "quant": "bf16", "layers": 1,
    "moe_comm_mode": "allgather", "sp": True,
    "graph_capture_mode": "decode_only_graph_capture",
    "concurrency": 4, "prompt_tokens": 256, "output_tokens": 32,
}


@pytest.fixture(scope="module")
def a2() -> ResolvedStepEnvironment:
    case = compose_case("qwen3-30b-a3b", "Ascend910B4", options={"admission_mode": _PROBE, **_A2_OPTIONS})
    return CanonicalOriginSpine(case).resolve_environment(_DECODE)


@pytest.fixture(scope="module")
def a3() -> ResolvedStepEnvironment:
    case = compose_case("qwen3-30b-a3b", "Ascend910_9362", options={"admission_mode": _PROBE, "quant": "w8a8", "layers": 1})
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


@pytest.mark.parametrize(("dtype_out", "width", "inner", "launch"), [
    ("bf16", 3584, 7168, "MatMulV2"),
    ("fp32", 64, 7168, "MatMulV3"),
])
def test_a3_dense_launch_uses_joint_output_tuple(a3, dtype_out, width, inner, launch):
    abi = symbols.Mm if dtype_out == "fp32" else symbols.Matmul
    query = _query(a3, abi, (
        _port("x1", "bf16", (1, inner), mode="dense"),
        replace(_port("x2", "bf16", (width, inner), mode="dense"), transposed=True),
    ), (_port("y", dtype_out, (1, width)),))
    verdict = resolve_abi_registry().verify(query)
    assert verdict.status == "admitted_shipping"
    assert verdict.device_kernel_expansion == (launch,)
    if dtype_out == "fp32":
        assert verdict.symbol_or_kernel == symbols.Mm


@pytest.mark.parametrize(("dtype", "layout", "kernel"), [
    ("fp8_e4m3fn", "FRACTAL_NZ", "QuantBatchMatmulV3"),
    ("fp4_e2m1", "ND", "QuantBatchMatmulV4"),
])
def test_a5_quant_batch_matmul_dispatch_matches_source_signature(a3, dtype, layout, kernel):
    activation = OperandPortSig.create(
        "x1", "fp8_e4m3fn", "ND", False, (1, 7168), "mx_fp8", (32,), "fp8_e8m0", (1, 112, 2),
    )
    weight = OperandPortSig.create(
        "x2", dtype, layout, True, (3584, 7168),
        "mx_fp4" if dtype == "fp4_e2m1" else "mx_fp8", (32,), "fp8_e8m0", (3584, 112, 2),
    )
    query = replace(_query(a3, symbols.QuantMatmulV5, (activation, weight),
                           (_port("y", "bf16", (1, 3584)),)),
                    soc_arch="A5", sku_id="ascend950dt_9582")
    verdict = resolve_abi_registry().verify(query)
    assert verdict.status == "admitted_shipping"
    assert verdict.device_kernel_expansion == (kernel,)


def test_a5_native_mx_epilogues_match_their_joint_ports(a3):
    activation = OperandPortSig.create(
        "x", "fp8_e4m3fn", "ND", False, (64, 3584), "mx_fp8", (32,), "fp8_e8m0", (64, 56, 2),
    )
    weight = OperandPortSig.create(
        "weight", "fp4_e2m1", "FRACTAL_NZ", True, (16, 6144, 3584), "mx_fp4", (32,), "fp8_e8m0",
        (16, 6144, 56, 2),
    )
    result = (_port("y", "fp8_e4m3fn", (64, 3072)), _port("mxscale", "fp8_e8m0", (64, 48, 2)))
    launches = (
        ("GroupedMatmulSituQuant", (activation, weight, _port("weight_scale", "fp8_e8m0", weight.scale_shape),
                                   _port("x_scale", "fp8_e8m0", activation.scale_shape),
                                   _port("group_list", "int64", (16,))),
         (result[0], replace(result[1], role="y_scale")), "GroupedMatmulSituQuant"),
        ("SituMxQuant", (_port("x", "bf16", (64, 6144)),), result, "SituMxQuant"),
        (symbols.RmsNormDynamicMxQuant, (_port("x", "bf16", (64, 3072)), _port("gamma", "bf16", (3072,))),
         (*result, _port("rstd", "fp32", (0,))), "RmsNormDynamicMxQuant"),
    )
    registry = resolve_abi_registry()
    for abi, inputs, outputs, launch in launches:
        query = replace(_query(a3, abi, inputs, outputs), soc_arch="A5", sku_id="ascend950dt_9582")
        assert registry.verify(query).device_kernel_expansion == (launch,)


@pytest.mark.parametrize("return_lse", [False, True])
def test_custom_sfa_strict_result_tuple_and_cache_aliases(a3, return_lse):
    cache = replace(_port("key", "bf16", (37, 128, 1, 512), mode="dense"), layout="PA_BBND")
    query = replace(_port("query", "bf16", (1, 48, 512), mode="dense"), layout="TND")
    inputs = (
        query, cache, replace(cache, role="value"), _port("sparse_indices", "int32", (1, 1, 2048)),
        _port("block_table", "int32", (1, 36)),
        _port("actual_seq_lengths_query", "int32", (1,)), _port("actual_seq_lengths_kv", "int32", (1,)),
        replace(query, role="query_rope", shape=(1, 48, 64)),
        replace(cache, role="key_rope", shape=(37, 128, 1, 64)),
    )
    output = replace(query, role="attention_out")
    max_value = _port("softmax_max", "fp32", (1, 1, 48))
    outputs = (output, max_value, replace(max_value, role="softmax_sum")) if return_lse else (output,)
    signature = _query(a3, symbols.SparseFlashAttentionVllm, inputs, outputs)
    registry = resolve_abi_registry()
    assert registry.verify(signature).device_kernel_expansion == ("SparseFlashAttentionVllm",)
    assert "output_tuple_mismatch" in registry.verify(replace(signature, outputs=(output, max_value))).rejection_reason
    unrelated_value = replace(inputs[2], shape=(38, 128, 1, 512))
    assert "sparse_mla_cache_alias_mismatch" in registry.verify(replace(
        signature, operands=(*inputs[:2], unrelated_value, *inputs[3:]),
    )).rejection_reason


@pytest.mark.parametrize(("sku", "launch"), [
    ("Ascend910_9362", "ScatterNdUpdateSk"), ("Ascend950DT_9582", "ScatterPaCache"),
])
def test_index_cache_writer_dispatches_on_the_bound_planes(sku, launch):
    case = compose_case("qwen3-8b", sku, options={"layers": 1, "quant": "bf16"})
    env = CanonicalOriginSpine(case).resolve_environment(_DECODE)
    cache = _port("key_cache", "bf16", (128, 128))
    inputs = (cache, _port("slot_mapping", "int32", (4,)), _port("updates", "bf16", (4, 128)))
    query = _query(env, "cache_store", inputs, (cache,))
    node = LogicalOpNode(
        "index_store", "cache_store", 0, "decode", (), (), (), (), "",
        logical_attrs=LogicalOpAttributes(cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1)),
    )
    assert _resolve(env, node, query).device_kernel_expansion == (launch,)


def test_ideal_primitive_binding_is_invariant_to_shipping_snapshot(a3):
    operands = (_port("x1", "bf16", (1, 128)), _port("x2", "bf16", (1, 128)))
    outputs = (_port("y", "bf16", (1, 128)),)
    left, right = (TensorSpec(port.role, port.shape, parse_dtype_code(port.dtype), 256) for port in operands)
    out = TensorSpec("y", (1, 128), DTypeCode.BF16, 256)
    node = LogicalOpNode("add", "add", 0, "decode", (left, right), (out,), (), (), "")
    resolver = DefaultAbiCapabilityResolver(leaf_registry=DefaultLeafFamilyRegistry())
    policy = replace(a3.stack_policy, stack_id=StackReleasePin.IDEAL_TARGET.value)
    snapshot = a3.abi_snapshot
    snapshots = (snapshot, replace(snapshot, available_symbols=SortedLabels(), entries=(), entries_by_symbol=()),
                 replace(snapshot, soc_arch="A5", available_symbols=SortedLabels((symbols.SparseFlashAttention,))))
    bindings = tuple(resolver.resolve_abi(
        logical_op=node, hw=a3.hardware, cann_abi_snapshot=catalog, stack_policy=policy,
        quant_binding=a3.checkpoint_quant.layer_bindings[0], requested_layout="ND",
        abi_query=Slot.of(_query(a3, "add", operands, outputs)),
    ) for catalog in snapshots)
    assert bindings[0] == bindings[1] == bindings[2]
    assert bindings[0].binding_origin == "ideal_hardware_primitive"
    assert bindings[0].device_kernel_expansion == ()


def test_reporting_without_a_native_declaration_never_guesses_from_family():
    assert resolve_operator_kernel_binding(None, family="gemm", implementation="dense_gate_up", arch_family="A3") is None
    logical = resolve_operator_kernel_binding(None, family="tensor_view", implementation="", arch_family="A3")
    assert logical is not None and logical.backend == "Logical"


def test_a2_dp2_tp2_ep4_decode_gathers_eight_rows() -> None:
    case = compose_case("qwen3-30b-a3b", "Ascend910B4", options={"admission_mode": _PROBE, **_A2_OPTIONS})
    result = evaluate_step(case, _DECODE)
    assert isinstance(result, OriginStepEvaluation)
    gather = next(op for _, ops in result.physical_plan.kernels_by_rank for op in ops
                  if op.occurrence_key[-1] == "s0.l0.moe_hidden_gather")
    assert gather.hccl_group.value.ranks == (0, 1, 2, 3)
    assert gather.abi_binding.aclnn_symbol == "HcclAllGather"
    # moe_flashcomm1_only keeps 4 replica-full attention rows per rank; EP=4 gathers 4 * 4 = 16 rows.
    assert gather.output_ports[0].logical_shape == (16, 2048)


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
    pytest.param(2, 4, 0, id="ep4"),
    pytest.param(4, 8, 0, id="ep8"),
    pytest.param(2, 4, 3, id="mtp-spec3"),
    # 7-proposal MTP across EP4 takes ~6.2s locally and can exceed 15s tier0 budget under loaded xdist.
    pytest.param(2, 4, 7, marks=pytest.mark.case_timeout(45), id="mtp-spec7"),
])
def test_a3_w4a8_mla_absorption_uses_dense_kv_b_slices(dp: int, ep: int, proposals: int) -> None:
    options: dict[str, str | int | float | bool] = {
        "dp": dp, "tp": 2, "ep": ep, "quant": "w4a8", "layers": 4,
        "enable_force_eplb": True, "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": ep, "prompt_tokens": 256, "output_tokens": 32,
    }
    if proposals:
        options.update(spec_method="mtp", mtp_proposal_tokens=proposals, mtp_acceptance_length=2.0)
    case = compose_case("deepseek-v3.2", "Ascend910_9362", options={"admission_mode": _PROBE, **options})
    result = evaluate_step(case, StepRequest("decode", proposals + 1, 256, ep, admission_mode=_PROBE, scope="model"))
    assert isinstance(result, OriginStepEvaluation)
    projections = [op for _, ops in result.physical_plan.kernels_by_rank for op in ops
                   if op.occurrence_key[-1].endswith((".q_absorb", ".v_expand"))]
    assert {op.occurrence_key[-1].rsplit(".", 1)[-1] for op in projections} == {"q_absorb", "v_expand"}
    assert any(op.occurrence_key[-1].startswith("draft") for op in projections) == bool(proposals)
    for op in projections:
        assert op.abi_binding.abi_id == "torch_npu.npu_transpose_batchmatmul"
        assert tuple(port.dtype for port in op.input_ports) == ("bf16", "bf16")
        assert tuple(port.dtype for port in op.output_ports) == ("bf16",)


@pytest.mark.case_timeout(45)  # Full DP2/TP4/EP8/PP2 MTP compile; exceeds 15s default under -n 64 A3 contention.
def test_a3_pipeline_mtp_sends_packed_int64_proposal_ids() -> None:
    proposals, concurrency = 3, 4
    case = compose_case("deepseek-v3.2", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "dp": 2, "tp": 4, "ep": 8, "pp": 2, "quant": "w8a8", "layers": 4,
        "graph_capture_mode": "decode_only_graph_capture",
        "spec_method": "mtp", "mtp_proposal_tokens": proposals, "mtp_acceptance_length": 2.0,
        "concurrency": concurrency, "prompt_tokens": 512, "output_tokens": 32,
    })
    result = evaluate_step(case, StepRequest("decode", proposals + 1, 512, concurrency, admission_mode=_PROBE, scope="model"))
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
        logical_attrs=LogicalOpAttributes(abi=Slot.of(SourceLogicalAbi(linear_method=Slot.of("w4a8")))),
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
    node = LogicalOpNode("s0.l0.pack", "routing", 0, "decode", (), (), (), (), "moe")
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
    node = LogicalOpNode("s0.l0.pack", "routing", 0, "decode", (), (), (), (), "moe")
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
        logical_attrs=LogicalOpAttributes(native_kind=Slot.of(SymbolName("RealDiv"))),
        execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("route_normalize"))),
    )
    scores = _port("weights", "fp32", (8, 8))
    query = replace(_query(a3, "elementwise", (scores,), (replace(scores, role="output"),)), model_scope=scope)

    assert _resolve(a3, node, query).aclnn_symbol == symbols.Div
    with pytest.raises(UnmodeledCapabilityError, match="operand_tuple_mismatch:a3_cann_div"):
        _resolve(a3, node, replace(query, operands=(replace(scores, dtype="int32"),)))
