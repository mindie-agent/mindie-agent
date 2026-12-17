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
from _support.clean_step import compile_clean_step
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_step as evaluate_step
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.abi.port_projection import project_caller_query
from mindie_agent.sim.hub.abi.types import AbiCallContext, AbiDescriptor
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    SourceLogicalAbi,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.abi_query import build_abi_query
from mindie_agent.sim.hub.lowering.physical_inputs import physical_inputs
from mindie_agent.sim.hub.lowering.semantics import logical_attributes
from mindie_agent.sim.hub.lowering.specs_matrix_attn import index_quant_cache_spec
from mindie_agent.sim.hub.lowering.values import (
    abi_ports,
    physical_layouts,
    prepare_rank_inputs,
    resolve_inputs,
    tensor_ports,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, ResolvedStepEnvironment
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    SortedLabels,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpMoeContract
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.results import resolve_operator_kernel_binding
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.schema.abi import AbiQueryKey, ModelScope, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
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


def test_a5_indexer_compress_epilog_is_an_inplace_byte_cache() -> None:
    """Bind the V4 device call to real 128-wide paged K and FP32 scale geometry."""
    case = compose_case("deepseek-v3.2", "Ascend950DT_9582", options={
        "layers": 1, "quant": "bf16", "admission_mode": _PROBE, "indexer_kv_dtype": "fp8_e4m3",
    })
    spine, env, graph, plan = compile_clean_step(case, _DECODE)
    rank, nodes = graph.nodes_by_rank[0]
    prepared = prepare_rank_inputs(rank, nodes)
    by_id = {n.op_id: n for n in nodes}
    # Isolate ABI selection from model policy. The same typed cache producer
    # has a two-plane CANN call and a single combined-page custom op.
    owner, = (n for n in nodes if n.semantic_kind == "indexer_quant_cache")
    symbol = Slot.of(SymbolName("IndexerCompressEpilogV2"))
    writer = replace(
        owner, logical_attrs=replace(owner.logical_attrs, native_kind=symbol),
        execution=replace(
            owner.execution, lowering=replace(owner.execution.lowering, kernel=symbol, native_kind=symbol),
            attention=replace(owner.execution.attention, cache_epilog=symbol),
        ),
    )
    x = resolve_inputs(writer, writer.data_deps, prepared.values, by_id)
    inputs = physical_inputs(
        writer, x, graph, rank, case.model.vocab_size, case.model.hidden_size,
        (), by_id, prepared, embedding_tp=1, ideal=False,
    )
    outputs = prepared.values[owner.op_id]
    in_ports = tuple(abi_ports(inputs, tuple(tensor_ports(inputs, inputs=True))))
    out_ports = tuple(abi_ports(outputs, tuple(tensor_ports(outputs))))
    query = build_abi_query(writer, env.hardware, env.abi_snapshot, graph, EMPTY_SLOT, in_ports, out_ports, by_id).value
    cache, source, slots = query.operands
    assert query.outputs == (cache,)
    assert (cache.role, cache.dtype) == ("cache", "uint8")
    assert cache.shape == (*owner.port_geometries[0].geometry.abi_physical_view.view_dims[:-1], 132)
    assert (source.role, source.dtype, source.shape) == ("x", "bf16", (4, 128))
    assert (slots.role, slots.dtype, slots.shape) == ("slot_mapping", "int32", (4,))
    binding = _resolve(env, writer, query)
    assert binding.abi_id == "IndexerCompressEpilogV2"
    assert binding.aclnn_symbol == "_C_ascend.indexer_compress_epilog_v2"
    assert binding.device_kernel_expansion == ("IndexerCompressEpilogV2",)
    assert binding.abi_verification_basis == "range_inferred_shipping"
    spec = index_quant_cache_spec(writer, binding, inputs, outputs, EMPTY_SLOT)
    assert (spec.index_write_kind, spec.row_bytes, spec.scale_bytes_per_token) == ("quantize", 128, 4)
    assert spec.index_input_rows == spec.slot_count == spec.tokens == 4
    for invalid in (
        replace(binding, abi_id="unknown_write", aclnn_symbol="unknown_write"),
        replace(binding, aclnn_symbol=symbols.ScatterNdUpdate),
    ):
        with pytest.raises(ModelingError, match="index_cache_writer_binding_invalid"):
            index_quant_cache_spec(writer, invalid, inputs, outputs, EMPTY_SLOT)
    base, = (op for op in plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == owner.op_id)
    assert base.abi_binding.aclnn_symbol == symbols.IndexerQuantCache
    work = spine.lower_kernel(replace(base, abi_binding=binding, spec=spec), plan.hardware_env).source.total_work
    assert work.mte2_aiv_bytes == 4 * (128 * 2 + 4)
    assert work.mte3_bytes == 4 * (128 + 4)
    plane, = writer.ports.kv_ports
    bad = replace(writer, ports=replace(writer.ports, kv_ports=(replace(plane, row_bytes=Slot.of(128)),)))
    with pytest.raises(ModelingError, match="invalid_byte_cache"):
        build_abi_query(bad, env.hardware, env.abi_snapshot, graph, EMPTY_SLOT, in_ports, out_ports, by_id)
    with pytest.raises(ModelingError, match="invalid_geometry"):
        build_abi_query(writer, env.hardware, env.abi_snapshot, graph, EMPTY_SLOT,
                        (source, replace(slots, dtype="int64")), out_ports, by_id)


_MX_INDEX_QUANT = OpQuantContract(
    input_format=Slot.of(DTypeCode.BF16), payload_dtype=Slot.of(DTypeCode.MXFP4), scale_dtype=Slot.of(DTypeCode.FP8_E8M0),
    group_size=Slot.of(32), scale_count=Slot.of(4), packed_elements=Slot.of(2), slot_dtype=Slot.of(DTypeCode.INT32),
)


@pytest.mark.parametrize(("rows", "stored"), [(1, 0), (1, 1), (15, 7)])
def test_mxfp4_index_writer_binds_full_coordinates_and_only_live_destinations(rows: int, stored: int) -> None:
    """Exercise the typed caller, shipping ABI and device work without assuming a frontend choice."""
    case = compose_case("deepseek-v4.1-flash", "Ascend950DT_9582", options={
        "layers": 3, "quant": "mxfp8_mxfp4", "admission_mode": _PROBE,
    })
    spine, env, graph, plan = compile_clean_step(case, _DECODE)
    rank, nodes = graph.nodes_by_rank[0]
    symbol = Slot.of(SymbolName("quantize_mxfp4_indexer"))
    writer = LogicalOpNode("write", "indexer_quant_cache", 2, "prefill", (), (), (), (), "", quant=_MX_INDEX_QUANT)
    writer = replace(writer, execution=replace(
        writer.execution, lowering=replace(writer.execution.lowering, native_kind=symbol, kernel=symbol),
        attention=replace(writer.execution.attention, valid_store_rows=Slot.of(stored),
                          cache_kind=Slot.of("index_store"), cache_epilog=symbol),
    ))
    writer = replace(writer, logical_attrs=logical_attributes(writer, graph.checkpoint_quant.cache_state_abi))
    x = typed_value(producer="src", dtype="bf16", shape=(rows, 128), output="key", role="input", source="physical_operand")
    by_id = {n.op_id: n for n in nodes}
    inputs = physical_inputs(
        writer, (x,), graph, rank, case.model.vocab_size, case.model.hidden_size,
        (), by_id, prepare_rank_inputs(rank, nodes), embedding_tp=1, ideal=False,
    )
    outputs = (
        typed_value(producer="write", dtype="fp4_e2m1", shape=(stored, 128), output="key_cache",
                    role="declared_output", source="physical_operand"),
        typed_value(producer="write", dtype="fp8_e8m0", shape=(stored, 4), output="scale_cache",
                    role="scale", source="physical_operand"),
    )
    ip, op = tuple(tensor_ports(inputs, inputs=True)), tuple(tensor_ports(outputs))
    assert (ip[1].port_name, ip[1].logical_shape, ip[1].dtype) == ("slots", (rows, 2), DTypeCode.INT32)
    payload, scales = op
    assert payload.physical_bytes == stored * 64
    assert payload.scale_bytes == scales.physical_bytes == stored * 4
    assert (payload.scale_group_size, payload.scale_shape, payload.scales.bound_port) == (32, (stored, 4), "scale_cache")
    query = build_abi_query(
        writer, env.hardware, env.abi_snapshot, graph, EMPTY_SLOT,
        tuple(abi_ports(inputs, ip)), tuple(abi_ports(outputs, op)), by_id,
    ).value
    binding = _resolve(env, writer, query)
    assert binding.abi_id == binding.implementation_id == "_write_mxfp4_indexer_cache_kernel"
    spec = index_quant_cache_spec(writer, binding, inputs, outputs, EMPTY_SLOT)
    assert (spec.index_input_rows, spec.slot_count, spec.tokens) == (rows, rows, stored)
    assert (spec.row_bytes, spec.scale_bytes_per_token, spec.scale_plane) == (64, 4, "e8m0_block1x32")
    kernel = PhysicalKernelOp(
        (0, 0, rank, writer.op_id), (writer.op_id,), "sparse_indexer", binding,
        physical_layouts(inputs), physical_layouts(outputs), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=ip, output_ports=op, logical_attrs=writer.logical_attrs,
    )
    work = spine.lower_kernel(kernel, plan.hardware_env).source.total_work
    assert work.mte2_aiv_bytes == rows * (128 * 2 + 2 * 4)
    assert work.mte3_bytes == stored * (64 + 4)
    for slots in (replace(query.operands[1], shape=(rows, 1)), replace(query.operands[1], dtype="int64")):
        with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
            _resolve(env, writer, replace(query, operands=(query.operands[0], slots)))
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        _resolve(env, writer, replace(query, outputs=(query.outputs[0], replace(query.outputs[1], shape=(stored, 3)))))
    bad = replace(writer, execution=replace(
        writer.execution, attention=replace(writer.execution.attention, valid_store_rows=Slot.of(rows + 1)),
    ))
    with pytest.raises(ModelingError, match="mxfp4_index_cache_invalid_geometry"):
        index_quant_cache_spec(bad, binding, inputs, outputs, EMPTY_SLOT)
    if stored:
        # Composite MXFP4 already includes the E8M0 bytes. It cannot
        # describe a payload plane alongside a second scale result.
        composite = typed_value(producer="write", dtype="mxfp4", shape=(stored, 128), output="key_cache",
                                role="declared_output", source="physical_operand")
        with pytest.raises(ModelingError, match="mxfp4_index_cache_invalid_geometry"):
            index_quant_cache_spec(writer, binding, inputs, (composite, outputs[1]), EMPTY_SLOT)


def test_mxfp4_query_flattens_all_heads_and_packs_four_scale_bytes_in_one_store() -> None:
    case = compose_case("deepseek-v4.1-flash", "Ascend950DT_9582", options={
        "layers": 3, "quant": "mxfp8_mxfp4", "admission_mode": _PROBE,
    })
    env = CanonicalOriginSpine(case).resolve_environment(_DECODE)
    abi = SourceLogicalAbi(packed_elements=Slot.of(2), scale_count=Slot.of(4))
    node = LogicalOpNode("query", "quantize", 2, "prefill", (), (), (), (), "",
                         logical_attrs=LogicalOpAttributes(abi=Slot.of(abi)), quant=_MX_INDEX_QUANT)
    query = _query(env, "quantize", (_port("input", "bf16", (3, 64, 128)),), (
        _port("payload", "fp4_e2m1", (3, 64, 128)), _port("activation_scales", "fp8_e8m0", (3, 64, 4)),
    ))
    binding = _resolve(env, node, query)
    assert binding.abi_id == "_quantize_mxfp4_indexer_kernel"
    call = AbiCallContext(node, env.hardware.soc_arch, env.checkpoint_quant.layer_bindings[2],
                          "ND", env.stack_policy, EMPTY_SLOT, frozenset())
    projected = project_caller_query(call, AbiDescriptor(binding.implementation_id, binding.aclnn_symbol, "triton"), query)
    assert [(p.dtype, p.shape) for p in (*projected.operands, *projected.outputs)] == [
        ("bf16", (3 * 64, 128)), ("int8", (3 * 64, 64)), ("int32", (3 * 64,)),
    ]
    for shape in ((3, 4), (3, 64, 3), (3 * 64, 4)):
        with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
            _resolve(env, node, replace(query, outputs=(query.outputs[0], replace(query.outputs[1], shape=shape))))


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
    result = evaluate_step(case, StepRequest("verify", proposals + 1, 512, concurrency, admission_mode=_PROBE, scope="model"))
    assert isinstance(result, OriginStepEvaluation)
    transfers = [op for _, ops in result.physical_plan.kernels_by_rank for op in ops
                 if op.occurrence_key[-1] == "draft_proposal_transfer"]
    assert {op.occurrence_key[0] for op in transfers} == {0, 1}
    assert len(transfers) == 2
    for op in transfers:
        assert op.spec.kind == "collective" and op.spec.collective == "send"
        assert op.spec.comm_axis == "pp" and op.spec.payload_bytes == 8 * concurrency * proposals
        assert "draft2.proposals" in op.control_deps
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
