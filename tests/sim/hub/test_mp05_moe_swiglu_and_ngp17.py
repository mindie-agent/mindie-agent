# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import ctypes
import os
from dataclasses import replace
from importlib import import_module

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import (
    _shared_int32_matmul,
    load_cann_abi_snapshot,
    resolve_abi_registry,
    shared_swiglu_fused_width,
)
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.physical_plan import _kernel_work_budget, kernel_work_totals
from mindie_agent.sim.ir.subgraph_conservation import PrecisionTransition
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.stack_rules import resolve_stack_profile
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DecodeRequest
from tests.profiler.live_npu_bench_support import require_live_npu

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _case(model, hardware, **options):
    return compose_clean_case(model, hardware, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 1, "ep": 1,
        "quant": "w8a8", "graph_capture_mode": "eager", **options,
    })


def _plan(case):
    request = StepRequest("decode", 1, 256, (2,) * case.runtime.parallel.dp, scope="model", admission_mode=_PROBE)
    _, _, _, plan = compile_clean_step(case, request)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return plan


def _compile_mutated(
    model_name: str,
    sku: str,
    *,
    shared_intermediate_size: int,
    stack_pin: str,
    use_preset_w8a8: bool = False,
    **options,
):
    spec = build_clean_spec(model_name, sku, options={
        "admission_mode": _PROBE, "quant": "w8a8", "stack_version": stack_pin, **options,
    })
    if use_preset_w8a8:
        spec = replace(spec, opt=replace(spec.opt, quant_spec=quant_preset("w8a8")))
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    model = replace(
        scenario.model_spec,
        layer_plans=LayerSequence.from_layers(
            replace(layer, shared_intermediate_size=shared_intermediate_size)
            for layer in scenario.model_spec.layer_plans
        ),
    )
    return compile_logical_step(resolve_step(replace(scenario, model_spec=model), DecodeRequest(bs=2, ctx=256)))


@pytest.mark.parametrize("width", [128, 160, 256])
def test_rc1_admits_aligned_shared_width(width):
    assert shared_swiglu_fused_width(StackReleasePin.ASCEND_V0340RC1, width)


def test_rc1_rejects_unaligned_full_gate_width():
    with pytest.raises(ModelingError, match=r"NGP#17:.*lastdim=160:requires_multiple_of_64"):
        shared_swiglu_fused_width(StackReleasePin.ASCEND_V0340RC1, 80)


def _shared_160_nightly_plan():
    # Resolve with nightly first to mutate shared_intermediate_size=1280 (local 160, gate 320),
    # then verify both RC1 and nightly lower cleanly.
    spec = build_clean_spec("qwen3.8-flash-next", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 8, "dp": 1, "ep": 1,
        "num_devices": 8, "quant": "w8a8", "graph_capture_mode": "eager",
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    })
    nightly_sc = resolve_scenario(spec, enforce_production_admission=False)
    model = replace(
        nightly_sc.model_spec,
        layer_plans=LayerSequence.from_layers(
            replace(layer, shared_intermediate_size=1280) for layer in nightly_sc.model_spec.layer_plans
        ),
    )
    rc1_sc = replace(
        nightly_sc,
        model_spec=model,
        stack_profile=resolve_stack_profile("vllm-ascend", StackReleasePin.ASCEND_V0340RC1.value),
    )
    rc1_plan = compile_logical_step(resolve_step(rc1_sc, DecodeRequest(bs=2, ctx=256))).physical_plan
    rc1_plan.validate_executable_abis()
    assert rc1_plan.verify_work_conservation().value.is_clean
    nightly_plan = compile_logical_step(
        resolve_step(replace(nightly_sc, model_spec=model), DecodeRequest(bs=2, ctx=256)),
    ).physical_plan
    nightly_plan.validate_executable_abis()
    assert nightly_plan.verify_work_conservation().value.is_clean
    return nightly_plan


def _shared_kernel(kernels):
    return next(kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.DequantSwigluQuant
                and ".shared." in kernel.occurrence_key[-1])


@pytest.mark.parametrize("revision", [None, "rc1", "vllm-ascend-0.34.0rc1", StackReleasePin.ASCEND_V0340RC1])
def test_canary17_rc1_rejects_sharded_shared_width(revision):
    opts = {
        "admission_mode": _PROBE, "quant": "w8a8", "layers": 24, "n_routed_experts": 64,
        "tp": 8, "dp": 1, "ep": 8, "sp": True, "enable_flashcomm1": True,
    }
    if revision is not None:
        opts["stack_version"] = revision.value if isinstance(revision, StackReleasePin) else revision
    with pytest.raises(ModelingError, match=r"NGP#17:.*lastdim=160:requires_multiple_of_64"):
        case = compose_clean_case("qwen3.8-flash-next", "Ascend910_9362", options=opts)
        _plan(case)


def test_canary17_nightly_admits_sharded_shared_width():
    compiled = _compile_mutated(
        "qwen3.8-flash-next", "Ascend910_9362",
        shared_intermediate_size=1280,
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        layers=24, n_routed_experts=64, tp=8, dp=1, ep=8, sp=True, enable_flashcomm1=True,
    )
    for _, nodes in compiled.verified_program.graph.nodes_by_rank:
        shared = [node for node in nodes if node.semantic_kind == "dequant_swiglu_quant" and ".shared." in node.op_id]
        assert shared
        for node in shared:
            assert node.logical_inputs[0].shape[-1] == 320
            assert node.logical_outputs[0].shape[-1] == 160


def test_shared_160_lowers_on_rc1_and_nightly():
    plan = _shared_160_nightly_plan()
    for _, kernels in plan.kernels_by_rank:
        shared = _shared_kernel(kernels)
        assert shared.spec.n == 320 and shared.spec.k == 0
        assert kernel_work_totals(shared)[0] == 0
        assert tuple(port.dtype for port in shared.input_ports) == ("int32", "fp32", "fp32")
        assert tuple(port.dtype for port in shared.output_ports) == ("int8", "fp32")
        assert shared.input_ports[0].logical_shape == (shared.spec.m, 320)
        assert shared.output_ports[0].logical_shape == (shared.spec.m, 160)
        assert shared.input_ports[1].logical_shape == (320,)
        assert shared.input_ports[2].producer_op_id.endswith(".shared.gate_up_quant")
        budget = _kernel_work_budget(shared)
        assert dict(budget.work) == {
            ("vector_alu", "fp32"): shared.spec.m * (13 * 160 + 1),
            ("vector_reduce", "fp32"): shared.spec.m * 159,
            ("vector_sfu", "fp32"): shared.spec.m * 160,
        }
        assert sum(budget.work.values()) == kernel_work_totals(shared)[1]
        assert budget.transitions == {
            PrecisionTransition(DTypeCode.INT32, DTypeCode.FP32),
            PrecisionTransition(DTypeCode.FP32, DTypeCode.INT8),
        }
        gate = next(kernel for kernel in kernels if kernel.occurrence_key[-1].endswith(".shared.gate_up"))
        assert gate.abi_binding.aclnn_symbol == gate.abi_binding.abi_id == symbols.QuantMatmulV5
        assert gate.abi_binding.abi_verification_basis == "range_inferred_shipping"
        scale = next(port for port in gate.input_ports if port.port_name == "x2_scale")
        assert scale.dtype in {"bf16", "fp32"} and scale.logical_shape == (320,)
        assert sum(port.physical_bytes for port in gate.input_ports) == gate.spec.m * gate.spec.k + 320 * gate.spec.k + scale.payload_bytes
        down = next(kernel for kernel in kernels if kernel.occurrence_key[-1].endswith(".shared.down"))
        assert {port.producer_port_name for port in down.input_ports
                if port.producer_op_id == shared.occurrence_key[-1]} == {"output", "activation_scales"}

    for changes in ({"n": 2}, {"dtype_a": DTypeCode.BF16}):
        rank, kernels = plan.kernels_by_rank[0]
        shared = _shared_kernel(kernels)
        damaged = replace(shared, spec=replace(shared.spec, **changes))
        changed = (rank, tuple(damaged if kernel is shared else kernel for kernel in kernels))
        with pytest.raises(ModelingError, match="post_lowering_work_conservation_violation"):
            replace(plan, kernels_by_rank=(changed, *plan.kernels_by_rank[1:])).verify_work_conservation()


@pytest.mark.parametrize(("arch", "sku"), [("A3", _A3), ("A5", _A5)])
def test_shared_int32_gate_requires_documented_x2_scale(arch, sku):
    snapshot = load_cann_abi_snapshot(arch)
    rows = resolve_abi_registry().lookup(symbols.QuantMatmulV5, arch)
    assert rows
    assert {entry for row in rows for outputs in row.allowed_output_tuples for entry in outputs} == {"y:bf16:ND", "y:fp16:ND"}
    activation = OperandPortSig.create("x1", "int8", "ND", False, (2, 128), "none", (), "none", ())
    weight = OperandPortSig.create("x2", "int8", "FRACTAL_NZ", True, (320, 128), "none", (), "none", ())
    scale = OperandPortSig.create("x2_scale", "fp32", "ND", False, (320,), "none", (), "none", ())
    output = OperandPortSig.create("y", "int32", "ND", False, (2, 320), "none", (), "none", ())
    query = AbiQueryKey.create(
        soc_arch=arch, sku_id=sku, abi_id=symbols.QuantMatmulV5, graph_motif="quant_matmul",
        model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=(activation, weight, scale), outputs=(output,), rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none", reduction_kind="none",
        activation_kind="none", activation_params=(), has_bias=False, has_active_mask=False,
        dispatch_quant_mode=-1, shared_experts_per_rank=0, top_k=0, moe_expert_num=0, qk_rope_head_dim=0,
        mla_variant="none", sfa_dcp_active=False, pcp_size=1, kv_cache_dtype="none",
        has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False, enabled_stack_passes=frozenset(),
        stack_or_cann_version="9.3.0",
    )
    admitted = _shared_int32_matmul(query, snapshot, rows, "auto_default").value
    assert admitted.abi_verification_basis == "range_inferred_shipping"
    for invalid in ((), (replace(scale, shape=(160,)),), (replace(scale, dtype="int32"),)):
        assert not _shared_int32_matmul(
            replace(query, operands=(activation, weight, *invalid)), snapshot, rows, "auto_default",
        ).present


@pytest.mark.parametrize(("hardware", "symbol"), [
    (_A3, symbols.GroupedMatmulSwigluQuant),
    (_A5, symbols.GroupedMatmulSwigluQuantWeightNzV2),
])
def test_native_grouped_swiglu_dispatch_without_compile(hardware, symbol):
    plan = _plan(_case("qwen3.6-35b-a3b", hardware, tp=2, ep=2, num_devices=2, moe_comm_mode="mc2"))
    for _, kernels in plan.kernels_by_rank:
        fused = next(kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbol)
        down = next(kernel for kernel in kernels if kernel.occurrence_key[-1].endswith(".expert_down"))
        assert fused.spec.variant == "grouped_swiglu_quant"
        assert fused.spec.layout_b == "NZ"
        assert down.abi_binding.aclnn_symbol == symbols.GroupedMatmulV4
        assert {port.producer_port_name for port in down.input_ports
                if port.producer_op_id == fused.occurrence_key[-1]} == {"payload", "activation_scales"}


def test_separate_shared_swiglu_survives_generic_activation_fusion():
    compiled = _compile_mutated(
        "qwen3.6-35b-a3b", _A3,
        shared_intermediate_size=640,
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        use_preset_w8a8=True,
        layers=1, tp=8, dp=1, ep=1, num_devices=8, graph_capture_mode="full",
    )
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    launches = {kernel.abi_binding.aclnn_symbol for _, kernels in plan.kernels_by_rank
                for kernel in kernels if ".shared." in kernel.occurrence_key[-1]}
    assert symbols.SwiGlu in launches
    assert any(kernel.spec.kind == "vector_norm" and kernel.spec.variant == "quantize"
               for _, kernels in plan.kernels_by_rank for kernel in kernels
               if ".shared." in kernel.occurrence_key[-1])
    assert symbols.SwiGluQuant not in launches


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_shared_dequant_swiglu_publishes_int8_payload_and_fp32_scales():
    shared = _shared_kernel(_shared_160_nightly_plan().kernels_by_rank[0][1])
    torch, _ = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    entry = shared.abi_binding.aclnn_symbol
    assert entry == symbols.DequantSwigluQuant
    rows, columns = shared.input_ports[0].logical_shape
    assert columns == 320 and shared.output_ports[0].logical_shape == (rows, 160)
    accumulator = torch.ones((rows, columns), dtype=torch.int32, device=device)
    weight_scale = torch.ones(columns, dtype=torch.float32, device=device)
    row_scale = torch.ones(rows, dtype=torch.float32, device=device)
    payload = torch.empty((rows, 160), dtype=torch.int8, device=device)
    scales = torch.empty(rows, dtype=torch.float32, device=device)
    _launch_dequant_swiglu_v1(torch, entry, accumulator, weight_scale, row_scale, payload, scales)
    assert (payload.cpu() == 127).all()
    torch.testing.assert_close(scales.cpu(), torch.full((rows,), torch.sigmoid(torch.tensor(1.0)).item() / 127))


def _launch_dequant_swiglu_v1(torch, entry, accumulator, weight_scale, row_scale, payload, scales):
    library = ctypes.CDLL("libopapi.so")
    pointer, integer, size = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
    dimensions = ctypes.POINTER(integer)
    create = library.aclCreateTensor
    create.argtypes = (dimensions, size, ctypes.c_int, dimensions, integer, ctypes.c_int, dimensions, size, pointer)
    create.restype = pointer
    destroy = library.aclDestroyTensor
    destroy.argtypes = (pointer,)
    destroy.restype = ctypes.c_int
    prepare = getattr(library, entry + "GetWorkspaceSize")
    prepare.argtypes = (pointer,) * 7 + (
        ctypes.c_bool, ctypes.c_char_p, pointer, pointer, ctypes.POINTER(size), ctypes.POINTER(pointer),
    )
    prepare.restype = ctypes.c_int
    launch = getattr(library, entry)
    launch.argtypes = (pointer, size, pointer, pointer)
    launch.restype = ctypes.c_int
    acl_dtype = {torch.float32: 0, torch.int8: 2, torch.int32: 3}
    acl_format_nd = 2
    handles = []
    try:
        for tensor in (accumulator, weight_scale, row_scale, payload, scales):
            rank = tensor.dim()
            shape = (integer * rank)(*tensor.shape)
            strides = (integer * rank)(*tensor.stride())
            handle = create(shape, rank, acl_dtype[tensor.dtype], strides, 0, acl_format_nd, shape, rank, tensor.data_ptr())
            assert handle
            handles.append(handle)
        x, weight, row, y, output_scale = handles
        workspace_size, executor = size(), pointer()
        assert prepare(x, weight, row, None, None, None, None, True, b"dynamic",
                       y, output_scale, ctypes.byref(workspace_size), ctypes.byref(executor)) == 0
        workspace = torch.empty(workspace_size.value, dtype=torch.uint8, device=accumulator.device)
        torch.npu.synchronize()
        assert launch(workspace.data_ptr(), workspace_size, executor, torch.npu.current_stream().npu_stream) == 0
        torch.npu.synchronize()
    finally:
        for handle in handles:
            destroy(handle)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_grouped_swiglu_nz_payload_and_scales():
    from mindie_agent.profiler.bench.operators_moe_comm import build_grouped_matmul_swiglu_quant
    from tests.profiler.live_npu_bench_support import admit_live_npu_context

    torch, _, context = admit_live_npu_context()
    if context["soc_arch"] not in {"A3", "A5"}:
        pytest.skip("requires A3 or A5")
    assert import_module("vllm_ascend.utils").enable_custom_op()
    caller = "npu_grouped_matmul_swiglu_quant" if context["soc_arch"] == "A3" else "npu_grouped_matmul_swiglu_quant_v2"
    enqueue = build_grouped_matmul_swiglu_quant(torch, {
        "op": caller, "dtype": "int8", "shape": {"m": 8, "n": 256, "k": 128, "e": 2},
    }, context)
    payload, scales, *_ = enqueue()
    torch.npu.synchronize()
    assert payload.dtype == torch.int8 and payload.shape == (8, 128)
    assert scales.dtype == torch.float32 and scales.numel() == 8
