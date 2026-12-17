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
from mindie_agent.sim.catalog.cache_format import resolve_layer_cache_abis
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.physical_plan import _kernel_work_budget
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    evaluate_pred_step,
)

pytestmark = pytest.mark.tier0

_SCATTER_SK = "_C_ascend.npu_scatter_nd_update_sk"
_SCATTER_PA = "_C_ascend.npu_scatter_pa_kv_cache"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _decode(model, hardware, quant, **options):
    case = compose_pred_case(model, hardware, options={
        "layers": 4, "tp": 1, "quant": quant, "admission_mode": _PROBE, **options,
    })
    spine, _, _, plan = compile_pred_step(
        case,
        StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE),
    )
    return spine, plan


@pytest.mark.parametrize("dtype", ("bf16", "fp16", "fp32", "int8"))
def test_glm52_index_format_is_independent_of_mxfp4_weight_scales(dtype):
    model = load_model("glm-5.2")
    quant = replace(model.quant.value, weight_format="mxfp4", kv_dtype="bf16",
                    index_dtype=dtype, index_scale_dtype="fp16")
    patched = replace(model, quant=Slot.of(quant))
    layer = next(layer for layer in patched.layer_plans if layer.index_dim and layer.owns_index_k)
    caches = resolve_layer_cache_abis(patched, layer, ParallelSpec(), phase="decode")
    index, = (cache for cache in caches if cache.component_role == "index_k")
    payload, = (plane for plane in index.planes if plane.plane_kind == "payload")
    assert payload.dtype.value == dtype


def test_a3_indexer_declares_the_sealed_v2_tuple():
    row, = resolve_abi_registry().lookup("VllmAscendQuantLightningIndexerV2", "A3", available_only=True)
    assert row.entry_id == "a3_csrc_vllm_qli_v2"
    _, plan = _decode("deepseek-v4-flash-0731", "Ascend910_9382", "w8a8")
    kernels = [kernel for _, rank in plan.kernels_by_rank for kernel in rank
               if kernel.abi_binding.device_kernel_expansion == ("VllmAscendQuantLightningIndexerV2",)]
    assert kernels
    assert all(tuple(port.port_name for port in kernel.input_ports) == ("q", "k", "w", "q_descale", "k_descale")
               for kernel in kernels)
    assert all(("attention_qk", "fp16") in _kernel_work_budget(kernel).work for kernel in kernels)
    assert all(tuple(output.dtype for output in kernel.output_ports) == ("int32", "fp32") for kernel in kernels)
    assert plan.verify_work_conservation().value.is_clean


def test_glm52_mxfp4_bf16kv_compiles_without_index_scale_ports():
    _, plan = _decode("glm-5.2", "Ascend950DT_9582", "w4a4_mxfp4", kv_cache_dtype="bf16")
    stores = [kernel for _, rank in plan.kernels_by_rank for kernel in rank
              if kernel.logical_attrs.cache_kind == Slot.of("index_store")]
    assert stores
    assert all(port.dtype == "bf16" and not port.scale_dtype for kernel in stores for port in kernel.output_ports)
    assert plan.verify_work_conservation().value.is_clean


def test_a5_dsv4_compression_pool_supplies_typed_projection_passes():
    _, plan = _decode("deepseek-v4-flash-0731", "Ascend950DT_9582", "fp8")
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
    case = compose_pred_case(model, sku, options={"layers": layers, "tp": 1, "quant": quant, "admission_mode": _PROBE})
    tokens, context = (1, 128) if phase == "decode" else (128, 0)
    result = evaluate_pred_step(case, StepRequest(phase, tokens, context, 1, scope="model", admission_mode=_PROBE))
    plan = result.physical_plan
    receipt = result.evaluated_origin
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
