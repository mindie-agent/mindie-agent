# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, resolve_abi_registry
from mindie_agent.sim.hub.lowering import _compile_rank, _rank_inputs, project_logical_nodes
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, KernelId
from mindie_agent.sim.ir.feature_plan import AbiPinBinding
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.physical_plan import _kernel_work_budget
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.frontend.index_pool_builders import producer_logical
from mindie_agent.sim.prediction.frontend.index_representation import _plan_format
from mindie_agent.sim.prediction.frontend.quant_indexer_builders import _declare_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from tests.profiler.live_npu_bench_support import require_live_npu

pytestmark = pytest.mark.tier0

_SCATTER_SK = "_C_ascend.npu_scatter_nd_update_sk"
_SCATTER_PA = "_C_ascend.npu_scatter_pa_kv_cache"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _decode(model, hardware, quant, **options):
    case = compose_case(model, hardware, options={
        "layers": 4, "tp": 1, "quant": quant, "admission_mode": _PROBE, **options,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE),
    )
    return spine, invocation


@pytest.mark.parametrize("dtype", ("bf16", "fp16", "fp32", "int8"))
def test_glm52_index_format_is_independent_of_mxfp4_weight_scales(dtype):
    model = load_model("glm-5.2")
    quant = replace(model.quant.value, weight_format="mxfp4", kv_dtype="bf16",
                    index_dtype=dtype, index_scale_dtype="fp16")
    width = next(layer.index_dim for layer in model.layer_plans if layer.index_dim)
    fmt = _plan_format(quant, width)
    assert (fmt.dtype, fmt.group_size, fmt.scale_dtype) == (
        (dtype, width, "fp16") if dtype == "int8" else (dtype, 0, "none")
    )


@pytest.mark.parametrize("dtype", ("bf16", "int8"))
@pytest.mark.parametrize("context", (0, 3))
def test_kpool_writes_only_completed_rows(dtype, context):
    model = load_model("glm-5.3-flash")
    quant = replace(model.quant.value, index_dtype=dtype, index_scale_dtype="fp16")
    model = replace(model, quant=Slot.of(quant))
    layer = next(layer for layer in model.layer_plans if layer.index_kpool == 4)
    requests = (RequestView("request", 1, context, True, "decode"),)
    nodes, stored, _, _, _ = producer_logical(
        prefix="mla", stage=0, layer=layer.index, requests=tuple(r.request_id for r in requests),
        phase="decode", source="hidden", views=requests, plan=layer, model=model,
        quant=quant, matmul_quant=quant, padded_tokens=1,
    )
    stores = [node for node in nodes if node.semantic_kind == "cache_store"
              and node.execution.attention.cache_kind == Slot.of("index_store")]
    if context == 0:
        assert not stores
        carry = nodes[-1]
        assert carry.op_id == stored and carry.semantic_kind == "view"
        assert carry.data_deps[0].endswith(".index_pool_tail_store")
        return
    store, = stores
    assert store.op_id == stored
    assert store.execution.attention.valid_store_rows.value == 1
    plane, = store.ports.kv_ports
    assert (plane.port.value, plane.width, plane.dtype.value) == ("key", layer.index_dim, dtype)
    assert store.execution.memory.slot_table_bytes.value == 8
    assert tuple(port.port.value for port in store.ports.tensor_inputs) == ("index_k",)
    if dtype == "int8":
        scale, = (node for node in nodes if node.execution.attention.cache_kind == Slot.of("index_scale_store"))
        assert scale.op_id in store.data_deps and scale.execution.memory.cache_row_bytes.value == 2
        assert tuple(port.port.value for port in scale.ports.tensor_inputs) == ("index_scales",)
    records = resolve_abi_registry().lookup(_SCATTER_SK, "A3", available_only=True)
    assert any(record.device_kernel_expansion == ("ScatterNdUpdateSk",) for record in records)


@pytest.mark.parametrize(("dtype", "symbol", "device_kernel"), (
    ("bf16", _SCATTER_SK, "ScatterNdUpdateSk"),
    ("bf16", _SCATTER_PA, "ScatterPaKvCache"),
    ("int8", _SCATTER_SK, "ScatterNdUpdateSk"),
))
def test_kpool_scatter_lowers_one_writable_plane_and_conserves_bytes(dtype, symbol, device_kernel):
    spine, invocation = _decode("glm-5.3-flash", "Ascend910_9382", "w8a8")
    case = spine.case
    layer = next(layer for layer in case.model.layer_plans if layer.index_kpool == 4)
    quant = replace(case.model.quant.value, index_dtype=dtype, index_scale_dtype="fp16")
    model = replace(case.model, quant=Slot.of(quant))
    requests = (RequestView("request", 1, 4095, True, "decode"),)
    hidden_tensor = TensorSpec("output", (1, model.hidden_size), DTypeCode.BF16, model.hidden_size * 2)
    hidden = LogicalOpNode(
        "mla.hidden", "view", layer.index, "decode", (), (hidden_tensor,), (), (), "view",
        requests=("request",),
    )
    prod_nodes, stored, _, _, _ = producer_logical(
        prefix="mla", stage=0, layer=layer.index, requests=("request",), phase="decode",
        source=hidden.op_id, views=requests, plan=layer, model=model, quant=quant,
        matmul_quant=quant, padded_tokens=1,
    )
    raw_nodes = (hidden, *prod_nodes)
    prepared = _rank_inputs(0, raw_nodes)
    store_ids = {op.op_id for op in raw_nodes if op.execution.attention.kv_plane_count == Slot.of(1)}
    prepared = replace(prepared, executable_edges={
        op_id: edges for op_id, edges in prepared.executable_edges.items() if op_id in store_ids
    })
    env = invocation.environment
    policy = replace(env.stack_policy, caller_pins=(AbiPinBinding(stored, KernelId(symbol)),))
    graph = invocation.logical_graph
    nodes = tuple(project_logical_nodes(raw_nodes, "decode", graph.checkpoint_quant.cache_state_abi, model=model))
    lowered = tuple(_compile_rank(
        0, nodes, env.hardware, policy, env.abi_snapshot, DefaultAbiCapabilityResolver(),
        graph, Topology(case.machine, case.runtime.parallel), EMPTY_SLOT, case, requests,
        prepared=prepared, prepared_replica=0,
    ))
    kernel, = (op for op in lowered if op.occurrence_key[-1] == stored)
    if dtype == "int8":
        scale, = (op for op in lowered if op.occurrence_key[-1] != stored)
        assert scale.abi_binding.device_kernel_expansion == ("ScatterNdUpdate",)
        assert scale.occurrence_key[-1] in kernel.control_deps
        assert not _kernel_work_budget(scale).work
    assert kernel.abi_binding.device_kernel_expansion == (device_kernel,)
    assert {port.port_name for port in kernel.input_ports} == {
        "key_cache", "slot_mapping", "payload" if dtype == "int8" else "output",
    }
    assert kernel.spec.kind == "cache_commit"
    assert kernel.spec.tokens == kernel.spec.slot_count == 1
    assert kernel.spec.cache_dtype == dtype
    assert kernel.spec.row_bytes > 0
    assert not _kernel_work_budget(kernel).work
    with pytest.raises(ModelingError, match="post_lowering_work_conservation_violation:index_cache_scatter"):
        _kernel_work_budget(replace(kernel, spec=replace(kernel.spec, row_bytes=0)))


def test_a3_indexer_declares_the_sealed_v2_tuple():
    model = load_model("deepseek-v4-flash-0731")
    layer = next(layer for layer in model.layer_plans if layer.indexer)
    requests = (RequestView("request", 1, 128, True, "decode"),)
    declared = _declare_logical(
        arch="A3", prefix="mla", stage=0, layer=layer.index, requests=tuple(r.request_id for r in requests),
        phase="decode", model=model, deps=(), views=requests, plan=layer,
        quant=model.quant.value, parallel=ParallelSpec(),
    )
    native = declared.execution.lowering.native_implementation.value
    assert tuple((port.port.value, port.dtype.value.value) for port in native.inputs) == (
        ("q", "int8"), ("k", "int8"), ("w", "fp16"), ("q_descale", "fp16"), ("k_descale", "fp16"),
    )
    assert tuple((port.port.value, port.dtype.value.value) for port in native.outputs) == (
        ("sparse_indices", "int32"), ("sparse_values", "fp32"),
    )
    row, = resolve_abi_registry().lookup("VllmAscendQuantLightningIndexerV2", "A3", available_only=True)
    assert row.entry_id == "a3_csrc_vllm_qli_v2"
    spine, invocation = _decode("deepseek-v4-flash-0731", "Ascend910_9382", "w8a8")
    plan = spine.compile_physical_plan(invocation.program, invocation)
    kernels = [kernel for _, rank in plan.kernels_by_rank for kernel in rank
               if kernel.abi_binding.device_kernel_expansion == ("VllmAscendQuantLightningIndexerV2",)]
    assert kernels
    assert all(tuple(port.port_name for port in kernel.input_ports) == ("q", "k", "w", "q_descale", "k_descale")
               for kernel in kernels)
    assert all(("attention_qk", "fp16") in _kernel_work_budget(kernel).work for kernel in kernels)
    assert all(tuple(output.dtype for output in kernel.output_ports) == ("int32", "fp32") for kernel in kernels)
    assert plan.verify_work_conservation().value.is_clean


def test_glm52_mxfp4_bf16kv_compiles_without_index_scale_ports():
    spine, invocation = _decode("glm-5.2", "Ascend950DT_9582", "w4a4_mxfp4",
                                kv_cache_dtype="bf16")
    plan = spine.compile_physical_plan(invocation.program, invocation)
    stores = [kernel for _, rank in plan.kernels_by_rank for kernel in rank
              if kernel.logical_attrs.cache_kind == Slot.of("index_store")]
    assert stores
    assert all(port.dtype == "bf16" and not port.scale_dtype for kernel in stores for port in kernel.output_ports)
    assert plan.verify_work_conservation().value.is_clean


def test_a5_dsv4_compression_pool_supplies_typed_projection_passes():
    spine, invocation = _decode("deepseek-v4-flash-0731", "Ascend950DT_9582", "fp8")
    plan = spine.compile_physical_plan(invocation.program, invocation)
    pools = [kernel for _, rank in plan.kernels_by_rank for kernel in rank if kernel.spec.kind == "vector_norm"
             and kernel.spec.compression_pool.present and kernel.spec.compression_pool.value.projection_passes.present]
    assert pools
    for kernel in pools:
        pool = kernel.spec.compression_pool.value
        assert pool.projection_passes.value == 6
        assert sum(_kernel_work_budget(kernel).work.values()) == pool.arithmetic()
    assert plan.verify_work_conservation().value.is_clean


_A5_MINIMAX_ACTIVATION_KERNELS = ("GenericBlockSparseAttention", "ClipByValueV2", "Muls", "Sigmoid", "Mul", "Add")
_A3_MINIMAX_ACTIVATION_KERNELS = ("GenericBlockSparseAttention", "ClippedSwiglu")


@pytest.mark.parametrize(("model", "layers", "sku", "quant", "phase", "expected"), (
    ("minimax-m3.1-flash", 1, "Ascend950DT_9582", "w8a8_mxfp8", "decode", _A5_MINIMAX_ACTIVATION_KERNELS),
    ("minimax-m3.1-flash", 1, "Ascend910_9362", "bf16", "prefill", _A3_MINIMAX_ACTIVATION_KERNELS),
    ("minimax-m3", 4, "Ascend950DT_9582", "w8a8_mxfp8", "prefill", _A5_MINIMAX_ACTIVATION_KERNELS),
    ("minimax-m3", 4, "Ascend910_9382", "w8a8", "decode", _A3_MINIMAX_ACTIVATION_KERNELS),
))
def test_minimax_evaluates_gbsa_and_clipped_swiglu(model, layers, sku, quant, phase, expected):
    case = compose_case(model, sku, options={"layers": layers, "tp": 1, "quant": quant, "admission_mode": _PROBE})
    spine = CanonicalOriginSpine(case)
    tokens, context = (1, 128) if phase == "decode" else (128, 0)
    invocation = spine.resolve_invocation(StepRequest(phase, tokens, context, 1, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    receipt = spine.evaluate(plan)
    assert plan.verify_work_conservation().value.is_clean
    assert receipt.subgraph_conservation.value.is_clean
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    has_clipped = any(
        kernel.abi_binding.device_kernel_expansion == ("ClippedSwiglu",)
        for _, rank in plan.kernels_by_rank for kernel in rank
    )
    assert has_clipped == ("ClippedSwiglu" in expected)
    for name in expected:
        bound = [kernel for _, rank in plan.kernels_by_rank for kernel in rank
                 if kernel.abi_binding.device_kernel_expansion == (name,)]
        assert bound
        for kernel in bound:
            replayed = evaluated[kernel.occurrence_key]
            assert replayed.implementation_id == kernel.abi_binding.implementation_id
            assert replayed.aclnn_symbol == kernel.abi_binding.aclnn_symbol
            assert replayed.compute_ops + replayed.vector_ops > 0


@pytest.mark.live_npu
@pytest.mark.case_timeout(45)
@pytest.mark.parametrize("dtype", ("bfloat16", "int8"))
def test_live_scatter_nd_updates_one_cache_plane(dtype):
    torch, _ = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    scatter = torch.ops._C_ascend.npu_scatter_nd_update_sk
    cache = torch.zeros((4, 128), dtype=getattr(torch, dtype), device=device)
    updates = torch.full((2, 128), 3, dtype=cache.dtype, device=device)
    slot_mapping = torch.tensor([[0], [2]], dtype=torch.int64, device=device)
    scatter(cache, slot_mapping, updates)
    expected = torch.zeros_like(cache)
    expected[::2] = updates
    torch.testing.assert_close(cache, expected)
