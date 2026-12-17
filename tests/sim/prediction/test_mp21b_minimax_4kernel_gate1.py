# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MiniMax's pinned Q/K norm, rotary, and sparse-attention caller boundaries."""

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.conservation import logical_state_planes
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import compile_pred_step, compose_pred_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_PREPARE = "_minimax_qknorm_rope_cache_kernel"
_METADATA = "GenericBlockSparseAttentionMetadata"

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("sku", ("Ascend910_9382", "Ascend950DT_9582"))
@pytest.mark.parametrize("model", ("minimax-m3", "minimax-m3.1-flash"))
def test_minimax_native_caller_contracts_on_conserved_plan(model: str, sku: str) -> None:
    case = compose_pred_case(model, sku, options={"layers": 4, "quant": "bf16"})
    _, _, logical_graph, physical = compile_pred_step(
        case, StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE),
    )
    physical.validate_executable_abis()
    receipt = physical.verify_work_conservation().value
    assert receipt.checked_entries > 0
    assert receipt.enforcement_mode == "strict_fail_closed"
    assert not receipt.violations

    ops = {op.op_id: op for _, nodes in logical_graph.nodes_by_rank for op in nodes}
    kernels = {kernel.occurrence_key[-1]: kernel for _, rank in physical.kernels_by_rank for kernel in rank}
    assert not any(
        "split_qkv_rmsnorm_mrope_kernel" in kernel.abi_binding.device_kernel_expansion
        for kernel in kernels.values()
    )
    assert any(layer.indexer for layer in case.model.layer_plans)
    metadata_kernels = {
        name for name, kernel in kernels.items()
        if kernel.abi_binding.device_kernel_expansion == (_METADATA,)
    }
    assert metadata_kernels
    for layer in case.model.layer_plans:
        prefix = f"s0.l{layer.index}"
        rotary = ops[f"{prefix}.rope"].execution.lowering
        if not layer.indexer:
            query_norm = ops[f"{prefix}.q_norm"]
            assert query_norm.execution.pointwise.norm_weight_offset.value == 1.0
            norm = query_norm.execution.lowering.native_implementation.value
            assert norm.native_kinds == ("GemmaRmsNorm",)
            assert tuple(port.port.value for port in norm.inputs) == ("x", "gamma")
            assert tuple(port.port.value for port in norm.outputs) == ("y", "rstd")
            assert rotary.native_kind.value.value == "_triton_rope"
            call = rotary.native_implementation.value
            assert call.native_kinds == ("_triton_rope",)
            assert tuple(port.port.value for port in call.outputs) == ("query", "key")
            continue
        assert f"{prefix}.q_norm" not in ops
        assert f"{prefix}.k_norm" not in ops
        assert not any(
            op.layer_idx == layer.index and op.semantic_kind == "cache_store" for op in ops.values()
        )
        assert f"{prefix}.index_topk" not in ops
        assert ops[f"{prefix}.index_wq"].ports.alias_of.value.value == f"{prefix}.qkv"
        assert ops[f"{prefix}.index_wk"].ports.alias_of.value.value == f"{prefix}.qkv"
        logical_nodes = {n.op_id: n for _, nodes in logical_graph.nodes_by_rank for n in nodes}
        assert logical_state_planes(logical_nodes[f"{prefix}.rope"]) == ("kv_k", "kv_v", "dsa_index")
        prepare = rotary.native_implementation.value
        assert prepare.native_kinds == (_PREPARE,)
        assert prepare.inputs[0].producer.value.value == f"{prefix}.qkv"
        assert tuple(port.port.value for port in prepare.outputs) == ("query", "key_cache", "value_cache")
        attention, = (op for op in ops.values() if op.layer_idx == layer.index and op.semantic_kind == "gqa")
        assert attention.execution.lowering.native_kind.value.value == symbols.GenericBlockSparseAttention
        assert metadata_kernels.intersection(
            (*attention.data_deps, *(ancestor for dep in attention.data_deps for ancestor in ops[dep].data_deps))
        )
    if sku == "Ascend910_9382":
        activation = kernels["s0.l0.swiglu"]
        assert activation.abi_binding.abi_id == symbols.ClippedSwiglu
        assert activation.abi_binding.device_kernel_expansion == ("ClippedSwiglu",)
        assert activation.input_ports[0].logical_shape[-1] == 2 * activation.output_ports[0].logical_shape[-1]
    else:
        assert not any(
            "ClippedSwiglu" in kernel.abi_binding.device_kernel_expansion
            for kernel in kernels.values()
        )
        chain_kinds = tuple(
            ops[f"s0.l0.swiglu{suffix}"].execution.lowering.native_implementation.value.native_kinds[0]
            for suffix in (".gate_clamp", ".up_clamp", ".gate_muls", ".gate_sigmoid", ".gate_mul", ".up_add", "")
        )
        assert chain_kinds == ("ClipByValueV2", "ClipByValueV2", "Muls", "Sigmoid", "Mul", "Add", "Mul")


def test_minimax_a3_w8a8_shared_expert_uses_dequant_swiglu_quant() -> None:
    case = compose_pred_case("minimax-m3.1", "Ascend910_9382", options={"layers": 4, "quant": "w8a8"})
    _, _, _, physical = compile_pred_step(
        case, StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE),
    )
    physical.validate_executable_abis()
    assert physical.verify_work_conservation().value.is_clean
    kernels = {kernel.occurrence_key[-1]: kernel for _, rank in physical.kernels_by_rank for kernel in rank}
    up = kernels["s0.l3.shared.gate_up"]
    down = kernels["s0.l3.shared.down"]
    fused, = (k for k in kernels.values() if up.occurrence_key[-1] in k.data_deps and k.occurrence_key[-1] in down.data_deps)
    assert fused.abi_binding.device_kernel_expansion == ("DequantSwigluQuant",)
    assert "s0.l3.shared.down.quantize" not in kernels


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
def test_live_minimax_prepare_publishes_queries_and_masks_paged_writes() -> None:
    torch, _ = require_live_npu()
    prepare = pytest.importorskip("vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache")
    device = torch.device("npu", torch.npu.current_device())
    rows, width, rotary = 2, 128, 64
    q_heads, kv_heads, index_heads = 2, 1, 1
    main_columns = (q_heads + 2 * kv_heads) * width
    index_columns = (index_heads + 1) * width
    packed = torch.ones((rows, main_columns + index_columns), dtype=torch.bfloat16, device=device)
    packed[:, (q_heads + kv_heads) * width:main_columns] = 2
    cos_sin = torch.zeros((rows, rotary), dtype=packed.dtype, device=device)
    cos_sin[:, :rotary // 2] = 1
    positions = torch.arange(rows, dtype=torch.int64, device=device)
    slots = torch.tensor([0, -1], dtype=torch.int64, device=device)
    index_slots = torch.tensor([1, -1], dtype=torch.int64, device=device)
    gamma = torch.zeros(width, dtype=packed.dtype, device=device)
    keys = torch.zeros((1, 16, kv_heads, width), dtype=packed.dtype, device=device)
    values = torch.zeros_like(keys)
    index = torch.zeros((1, 16, width), dtype=packed.dtype, device=device)

    query, index_query = prepare.minimax_qknorm_rope_cache(
        packed, cos_sin, positions, gamma, gamma, gamma, gamma, keys, values, index,
        slots, index_slots, rows, q_heads, kv_heads, index_heads, 1e-6,
    )

    torch.testing.assert_close(query, torch.ones_like(query))
    torch.testing.assert_close(index_query, torch.ones_like(index_query))
    expected_keys, expected_values, expected_index = (torch.zeros_like(cache) for cache in (keys, values, index))
    expected_keys[:, 0] = 1
    expected_values[:, 0] = 2
    expected_index[:, 1] = 1
    for actual, expected in zip((keys, values, index), (expected_keys, expected_values, expected_index), strict=True):
        torch.testing.assert_close(actual, expected)
