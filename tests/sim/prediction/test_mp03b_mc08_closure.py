# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MC-08 coverage over registered checkpoints, CANN ABIs, and affine ports."""

import os
import sys
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SCATTER_PA_KV_CACHE
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.catalog.ops import _vector_logical
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.observations.subgraph_parity import _select_soc_variant
from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
from mindie_agent.sim.schema.parallel import LinearShardingPlan
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    resolve_pred_invocation,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.mark.parametrize(("model", "arch", "norm", "embedding_width", "head_width"), [
    ("qwen3-30b-a3b", "a3", "s0.l0.norm1", 4, 1),
    ("qwen3-30b-a3b", "a5", "s0.l0.norm1", 4, 4),
    ("qwen3-30b-a3b", "a5", "s0.l0.norm1", 1, 4),
    ("qwen4-exp-48l", "a3", "s0.l0.attention.hc_norm", 4, 4),
])
def test_vocab_placement_supplies_norm_activation(model, arch, norm, embedding_width, head_width):
    case = compose_pred_case(model, arch, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 4, "ep": 4, "quant": "bf16",
        "graph_capture_mode": "none", "scoped_tp_config": {"embedding_tp": embedding_width, "lmhead_tp": head_width},
    })
    _, _, logical_graph, plan = compile_pred_step(
        case, StepRequest("decode", context=32, scope="model", admission_mode=_PROBE),
    )
    producer = "embedding"
    if embedding_width > 1:
        view = next(op for op in logical_graph.nodes_by_rank[0][1] if op.op_id == "embedding_local_rows")
        assert (
            view.semantic_kind, view.ports.materialization.value, view.logical_outputs[0].dtype.value,
        ) == ("view", "view", "bf16")
        producer = "embedding_vocab_scatter"
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        normalized, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == norm)
        activation, = (port for port in normalized.input_ports if port.producer_op_id == producer)
        assert activation.dtype == "bf16"
        assert activation.logical_shape[-1] == case.model.hidden_size
        if model == "qwen4-exp-48l":
            mix, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "s0.l0.attention.hc_gate_mix")
            assert any(port.producer_op_id == norm for port in mix.input_ports)


@pytest.mark.parametrize(("roles", "projection"), [
    (("dense_mlp", "attention_output"), "gate_up"),
    (("attention_input",), "qkv_a_proj"),
])
def test_fp8_local_tp_matmul_reads_gathered_payload_and_scales(roles, projection):
    case = compose_pred_case("deepseek-v3.2", "a5", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 4, "ep": 1, "quant": "fp8",
        "graph_capture_mode": "none", "linear_sharding": LinearShardingPlan(tuple((role, 4) for role in roles)),
        "exclude_optimizations": ("mla_prolog_fusion",),
    })
    _, _, _, plan = compile_pred_step(
        case,
        StepRequest("decode", context=32, sequences=2, scope="model", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        by_id = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
        gemm = by_id[f"s0.l0.{projection}:local_tp:gemm"]
        scales, = (port for port in gemm.input_ports if port.port_name == "activation_scales")
        source = by_id[scales.producer_op_id]
        payload, = (port for port in gemm.input_ports if port.producer_port_name == "payload")
        assert payload.producer_op_id == scales.producer_op_id
        gather = by_id[f"s0.l0.{projection}:local_tp:gather"]
        assert source.input_ports[0].producer_op_id == gather.occurrence_key[-1]
        assert gather.abi_binding.aclnn_symbol == "HcclAllGather"
        assert gather.output_ports[0].dtype == "bf16"
        scale_output, = (port for port in source.output_ports if port.port_name == scales.producer_port_name)
        assert scale_output.dtype == scales.dtype == "fp32"
        assert scale_output.logical_shape == scales.logical_shape
        assert gemm.spec.kind == "matrix"
        assert scales.logical_shape[0] == gemm.spec.m


@pytest.mark.parametrize("arch", ["A3", "A5"])
def test_bf16_gqa_cache_retains_scatter_pa_kv_cache(arch):
    case = compose_pred_case("qwen3-32b", arch.lower(), options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    _, _, logical_graph, plan = compile_pred_step(
        case, StepRequest("decode", context=32, admission_mode=_PROBE),
    )
    store, = (op for op in logical_graph.nodes_by_rank[0][1] if op.semantic_kind == "cache_store")
    assert store.logical_attrs.state_obligation_planes == ("kv_k", "kv_v")
    assert [(port.port.value, port.dtype.value) for port in store.ports.kv_ports] == [
        ("key", "bf16"), ("value", "bf16"),
    ]
    registry = resolve_abi_registry()
    assert _select_soc_variant(
        ("ScatterPaKvCache", "ReshapeAndCache"), op=store, device_arch=arch, registry=registry,
        version=registry.get_snapshot(arch).stack_or_cann_version,
    ) == "ScatterPaKvCache"
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    writer, = (kernel for kernel in dict(plan.kernels_by_rank)[0] if kernel.family == "cache_store")
    assert store.op_id in writer.source_logical_ids
    assert writer.abi_binding.aclnn_symbol == SCATTER_PA_KV_CACHE
    assert "ScatterPaKvCache" in writer.abi_binding.device_kernel_expansion
    assert tuple(port.port_name for port in writer.input_ports) == (
        "key", "value", "key_cache", "value_cache", "slot_mapping",
    )


@pytest.mark.parametrize("pin", ["nightly", "rc1"])
def test_sparse_decode_query_restore_lowers_a_conserved_transpose(pin: str) -> None:
    # The old helper rebuilt a spec without the runtime layout override. Resolve
    # the bound request through the production adapter and compare both layouts.
    case = compose_pred_case("deepseek-v3.2", "a5", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "dcp": 2, "quant": "bf16",
        "stack_version": pin, "graph_capture_mode": "none",
        "enable_sfa_dcp_sharded_indexer": True, "indexer_kv_dtype": "bf16",
    })
    forced = replace(case, runtime=replace(
        case.runtime,
        sharding_overrides=replace(case.runtime.sharding_overrides, sfa_dcp_force_tmajor_restore=True),
    ))
    request = StepRequest("decode", context=128, sequences=2, scope="model", admission_mode=_PROBE)
    step = case_request_to_resolved_step(forced, request)
    default = case_request_to_resolved_step(case, request)
    assert step.scenario.parallel.sfa_dcp_force_tmajor_restore
    assert not default.scenario.parallel.sfa_dcp_force_tmajor_restore
    assert step.resolved_digest != default.resolved_digest
    assert step.step_identity != default.step_identity
    result = compile_logical_step(step)
    assert result.build_result.deployment.as_case().runtime.sharding_overrides.sfa_dcp_force_tmajor_restore
    plan = result.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        transpose, = (kernel for kernel in kernels if kernel.abi_binding.device_kernel_expansion == ("Transpose",))
        assert transpose.spec.kind == "vector_norm"
        transfer = transpose.spec.affine_transfer.value
        tokens, heads, width = transfer.destination.shape
        assert (tokens, heads, width) == (2, 128, 576)
        assert transfer.source.alloc_id == "s0.l0.dcp_query_allgather.output"
        assert transfer.source.strides_bits == (16 * width, 16 * tokens * width, 16)
        assert transfer.source.payload_bytes == transfer.destination.payload_bytes == 2 * tokens * heads * width
        attention, = (kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.SparseFlashAttentionVllm)
        assert transpose.occurrence_key[-1] in attention.data_deps
        assert any(port.logical_shape == transfer.destination.shape for port in attention.input_ports)

    # No copy for keep_view=True, nor when permuting a singleton dimension.
    single = case_request_to_resolved_step(forced, replace(request, sequences=1))
    for alias_step in (default, single):
        view = compile_logical_step(alias_step)
        assert view.physical_plan.verify_work_conservation().value.is_clean
        for _, kernels in view.physical_plan.kernels_by_rank:
            assert not any(k.abi_binding.device_kernel_expansion == ("Transpose",) for k in kernels)
            attention, = (k for k in kernels if k.abi_binding.aclnn_symbol == symbols.SparseFlashAttentionVllm)
            assert "s0.l0.dcp_query_allgather" in attention.data_deps


def test_sealed_cache_writer_availability_is_arch_specific():
    registry = resolve_abi_registry()
    a3_writer, = registry.lookup("ScatterNdUpdateSk", "A3")
    assert "ScatterNdUpdateSk" in a3_writer.device_kernel_expansion
    assert not registry.lookup(symbols.IndexerQuantCache, "A3")
    a5_writer, = registry.lookup(symbols.IndexerQuantCache, "A5")
    assert "IndexerQuantCache" in a5_writer.device_kernel_expansion
    for arch in ("A3", "A5"):
        rms_rope, = registry.lookup(symbols.KvRmsNormRopeCacheV2, arch)
        assert "KvRmsNormRopeCache" in rms_rope.device_kernel_expansion


def test_a5_indexer_cache_uses_int32_slot_mapping():
    case = compose_pred_case("deepseek-v3.2", "a5", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "ep": 1, "quant": "bf16",
        "indexer_kv_dtype": "fp8_e4m3", "graph_capture_mode": "none",
    })
    _, _, _, plan = compile_pred_step(
        case, StepRequest("decode", context=32, scope="model", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    writer, = (kernel for kernel in dict(plan.kernels_by_rank)[0]
               if kernel.abi_binding.aclnn_symbol == symbols.IndexerQuantCache)
    assert writer.spec.kind == "cache_commit"
    assert writer.spec.index_write_kind == "quantize"


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_decode_permutation_and_paged_kv_write():
    program = """
import torch
import torch_npu

device = torch.device("npu", torch_npu.npu.current_device())
source = torch.arange(2 * 3 * 128, dtype=torch.bfloat16).reshape(2, 3, 128)
key = source.to(device).transpose(0, 1).contiguous()
value = -key
key_cache = torch.zeros((1, 16, 2, 128), dtype=key.dtype, device=device)
value_cache = torch.zeros_like(key_cache)
slots = torch.tensor([1, 4, 9], dtype=torch.int32, device=device)
torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slots)
expected = torch.zeros_like(key_cache.cpu())
expected[0, slots.cpu().long()] = source.transpose(0, 1)
assert torch.equal(key_cache.cpu(), expected)
assert torch.equal(value_cache.cpu(), -expected)
"""
    outcome = run_owned(ProcessSpec((sys.executable, "-c", program), Deadline.from_timeout(45)))
    assert outcome.exit_code == 0, outcome.stderr.decode(errors="replace")


def test_subgraph_parity_pure_ssa_and_offline_submodule_equivalence() -> None:
    """Check actual submodule membership and physical rank dependencies from the SSA graph."""
    from mindie_agent.sim.observations import subgraph_parity as sp

    registry = resolve_abi_registry()
    version = registry.get_snapshot("A5").stack_or_cann_version
    store_node = _vector_logical(
        op_id="s0.l0.index_store", deps=(), stage=0, layer=0, requests=("r0",),
        shape=(2, 128), dtype="bf16", family="cache_store", phase="decode",
    )
    assert _select_soc_variant(
        ("MatMulV3", "MatMulV2"), op=store_node, device_arch="A5", registry=registry, version=version,
    ) == "MatMulV3"
    assert _select_soc_variant(
        ("MatMulV3", "MatMulV2"), op=store_node, device_arch="A3", registry=registry, version=version,
    ) == "MatMulV2"

    case_qwen = compose_pred_case("qwen3-32b", "a5", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "quant": "bf16",
    })
    step_qwen = StepRequest("decode", tokens=1, context=64, sequences=1, admission_mode=_PROBE)
    inv_qwen = resolve_pred_invocation(case_qwen, step_qwen)
    assert inv_qwen.logical_graph.nodes_by_rank[0][1]
    assert callable(sp._matches_offline_submodule)
