# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""QLI ownership and cache conservation at valid-key and per-SKU boundaries."""

from __future__ import annotations

import os
from dataclasses import replace
from math import log2, prod

import pytest
from mindie_agent.contracts.abi_registry.symbols import AbiLaunchPath
from mindie_agent.sim.frontend import admit_and_compile_step, build_logical_graph
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering.ssa_ops import bind_indexer_v2_operands_logical
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs, resolve_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.hub_contracts import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    LeafKernelSpec,
    PagedAttentionParams,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_enums import KernelFamily, TransferPipe
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    abi_cube_work,
    kernel_work_totals,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.sparse_indexer import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import bind_quant_indexer_reduction
from mindie_agent.sim.prediction.operators.sparse_indexer.scheduling import index_schedule
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.values.typed import LoweringValue
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.live_npu_arch import require_live_arch

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_EMPTY_ATTRS = LogicalOpAttributes()


def _port(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    dtype_code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(dtype_code))
    return TensorPortContract(name, "ND", dtype_code, shape, shape, size, size)


def _op(
    family: KernelFamily,
    impl: str,
    symbol: str,
    spec: LeafKernelSpec,
    *,
    launch: AbiLaunchPath = "aclnn",
    inputs: tuple[TensorPortContract, ...] = (),
    outputs: tuple[TensorPortContract, ...] = (),
    attrs: LogicalOpAttributes = _EMPTY_ATTRS,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs, logical_attrs=attrs,
    )


def _quantized(rows: int, *, dtype: DTypeCode = DTypeCode.INT8) -> PhysicalKernelOp:
    weights = DTypeCode.FP16 if dtype == DTypeCode.INT8 else DTypeCode.FP32
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", fused_topk=True, index_heads=64,
        index_dim=128, query_dtype=dtype, cache_dtype=dtype, head_weight_dtype=weights,
        topk_items=512, request_spans=((1, rows),), scanned_rows=rows, return_values=True,
    )
    return _op(
        "sparse_indexer", "VllmAscendQuantLightningIndexerV2", "aclnnVllmAscendQuantLightningIndexerV2", spec,
        inputs=(_port("q", (1, 64, 128), dtype), _port("k", (rows, 128), dtype),
                _port("w", (1, 64), weights), _port("block_table", ((rows + 127) // 128,), "int32")),
        outputs=(_port("indices", (1, 1, 512), "int32"), _port("sparse_values", (1, 1, 512), "fp32")),
    )


def _program(op: PhysicalKernelOp, sku: str) -> LeafExecutionProgram:
    env = resolve_hardware_env(sku)
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, env)
    lower_leaf_program(program, env)
    return program


@pytest.mark.parametrize("sku", (_A3, _A5))
@pytest.mark.parametrize("rows", (0, 511, 512, 513))
def test_qli_single_panel_and_sentinel_publication(sku: str, rows: int) -> None:
    program = _program(_quantized(rows), sku)
    accesses = tuple(a for stage in program.stages for a in stage.hbm_accesses)
    external = {a.operand_port.value.value: a.logical_bytes for a in accesses if a.operand_port.present}
    assert external["indices"] == external["sparse_values"] == 512 * 4
    if rows == 0:
        assert not any(a.direction == "read" for a in accesses)
        assert program.total_work.aic_flops == ()
        assert program.total_work.total_aiv_ops == 512
        return
    assert external["k"] == rows * 128
    assert external["block_table"] == 4 * ((rows + 127) // 128)
    assert external["q"] == 64 * 128 and external["w"] == 64 * 2
    if sku == _A3:
        assert program.total_work.aic_flops == (("int8", 2 * rows * 64 * 128), ("fp16", 2 * rows * 64 * 16))
        assert program.memory_delta.workspace_peak_bytes == 64 * 16 * 2 + rows * 4
    else:
        padded = ((rows + 15) // 16) * 16
        # QLIV2Matmul rounds S1*G to 2*G before both LoadData and MMAD.
        assert program.total_work.aic_flops == ((DTypeCode.INT8, 2 * padded * (2 * 64) * 128),)
        assert program.useful_flops.value == ((DTypeCode.INT8, 2 * rows * 64 * 128),)
        assert program.memory_delta.workspace_peak_bytes == ((rows + 127) // 128) * 128 * 2
    assert all(a.aligned_bytes == a.hit_bytes + a.miss_bytes for a in accesses)


@pytest.mark.parametrize("topk", (1, 3, 512))
def test_cube_reduction_counts_active_queries_and_padded_topk_per_request(topk: int) -> None:
    launch = _quantized(16)
    assert launch.spec.kind == "sparse_indexer"
    spec = replace(launch.spec, batch_size=3, query_tokens=9, compress_ratio=4, topk_items=topk,
                   request_spans=((3, 3), (5, 7), (1, 16)))
    arch = resolve_hardware_env(_A3).microarch.value
    bound = bind_quant_indexer_reduction(spec, launch.abi_binding, arch)
    reduction = bound.quant_v2_reduction.value
    rows = (0, 0, 0, 0, 1, 1, 1, 1, 4)
    assert bound.visible_pairs() == sum(rows)
    assert reduction.active_query_rows == sum(row > 0 for row in rows)
    assert reduction.sentinel_fills == sum(max(0, topk - row) for row in rows)
    expected = sum(max(0, row - 1) for row in rows) if topk == 1 else sum(rows) * log2(topk)
    assert reduction.topk_comparisons == expected
    with pytest.raises(ValueError, match="reduction_disagrees_with_visibility"):
        bind_quant_indexer_reduction(replace(bound, request_spans=((3, 4), (5, 7), (1, 16))), launch.abi_binding, arch)


def test_split_s2_prefetch_is_not_an_extra_score_or_a_second_dram_scan() -> None:
    program = _program(_quantized(4096), _A5)
    score, sync, merge, _ = program.stages
    assert sync.stage_id == "scores_ready"
    assert {p.pipe: p.units for p in score.placement}["aic"] == tuple(range(32))
    key, = (a for a in score.hbm_accesses if a.operand_port.present and a.operand_port.value.value == "k")
    # Each 128-row task can prefetch a second panel except at the end.
    assert key.logical_bytes == (2 * 4096 - 128) * 128
    assert key.miss_bytes == 4096 * 128
    assert score.work.mte1_bytes == 32 * (2 * 64) * 128 + 4096 * 128
    assert score.work.aic_flops == ((DTypeCode.INT8, 2 * 4096 * (2 * 64) * 128),)
    # 16-bit ranking keys and 32-bit global indices, exactly one merge.
    assert sum(a.logical_bytes for a in merge.hbm_accesses) == 32 * 512 * (2 + 4)
    assert program.memory_delta.workspace_peak_bytes == 4096 * 2 + 32 * 512 * (2 + 4)


@pytest.mark.parametrize("dtype, payload", ((DTypeCode.MXFP4, 64), (DTypeCode.MXFP8, 128)))
def test_load2dmx_scales_are_one_e8m0_per_group(dtype: DTypeCode, payload: int) -> None:
    score = _program(_quantized(128, dtype=dtype), _A5).stages[0]
    # QueryNd2Nz reads one query group. The second group is L0 padding.
    assert score.work.mte1_bytes == (2 * 64 + 128) * (payload + 4)
    assert sum(a.logical_bytes for a in score.hbm_accesses if a.copy_pipe == TransferPipe.MTE2_AIC.value) == (64 + 128) * (payload + 4)


@pytest.mark.parametrize("arch35", (False, True))
def test_qli_mixed_request_owners_cover_each_key_once(arch35: bool) -> None:
    spec = SparseIndexerKernelSpec(
        batch_size=3, query_tokens=9, scanned_rows=32768, topk_items=2048,
        index_heads=64, index_dim=128, query_dtype=DTypeCode.INT8, cache_dtype=DTypeCode.INT8,
        request_spans=((2, 9), (6, 65537), (1, 131073)), compress_ratio=4,
    )
    schedule = index_schedule(
        spec, spec.request_spans, tuple(range(24)), tuple(range(48)), arch35=arch35, v2=True,
    )
    assert schedule.split_groups
    assert schedule.panel_rows == (128 if arch35 else 2048)
    assert sum(sum(g.widths) for g in schedule.groups) == sum(
        (end - count + i + 1) // 4 for count, end in spec.request_spans for i in range(count)
    )
    for group in schedule.groups:
        offset = 0
        for owner, segment in group.segments:
            assert owner in schedule.aic and segment.start == offset and len(segment)
            assert segment.start % schedule.panel_rows == 0
            offset = segment.stop
        assert offset == group.widths[-1]


@pytest.mark.parametrize("causal", (True, False))
def test_dual_bank_pairs_use_each_requests_window_and_completed_groups(causal: bool) -> None:
    # First chunk, chunk crossing a group boundary, and a saturated decode.
    spans = ((15, 15), (4, 132), (1, 4097))
    window, ratio, topk = 128, 2, 512
    paged = PagedAttentionParams(
        is_mqsmla_packed=True, ori_bank_tokens=window, cmp_ratio=ratio, cmp_bank_tokens=topk,
        selected_tokens=Slot.of(topk), precompression_lengths=tuple(total for _, total in spans),
    )
    spec = AttentionKernelSpec(
        variant="mqsmla_v41", phase="prefill", query_tokens=sum(q for q, _ in spans), batch_size=len(spans),
        sequences=tuple((q, min(total, window) + min(total // ratio, topk)) for q, total in spans),
        paged=Slot.of(paged), causal=causal,
    )
    expected = sum(
        min(window, end) + min(topk, end // ratio)
        for q, total in spans for end in (range(total - q + 1, total + 1) if causal else (total,) * q)
    )
    assert spec.visible_pairs() == expected
    with pytest.raises(ModelingError, match="attention_precompression_request_mismatch"):
        replace(spec, paged=Slot.of(replace(paged, precompression_lengths=(14, 132, 4097))))


@pytest.mark.parametrize(("phase", "tokens", "context", "stored"), (
    ("decode", 1, 512, 0), ("decode", 1, 513, 1), ("prefill", 15, 0, 7),
))
def test_mxfp4_live_slots_mask_both_cache_planes(phase: str, tokens: int, context: int, stored: int) -> None:
    spec = SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=HardwareTarget(sku=_A5, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1),
        opt=OptimizationSpec(quant="mxfp8_mxfp4"),
        expert=ExpertOverrides(layers=3),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = PrefillRequest(bs=1, prompt_len=tokens, prefix_len=context) if phase == "prefill" else DecodeRequest(bs=1, ctx=context)
    compiled = admit_and_compile_step(resolve_step(scenario, req), evaluate=False)
    built_graph = compiled.build_result
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)))
    plan = compiled.physical_plan
    op = next(op for op in plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l2.index_cache_store")
    assert isinstance(op.spec, CacheCommitKernelSpec)
    assert (op.spec.index_input_rows, op.spec.slot_count, op.spec.tokens) == (tokens, tokens, stored)
    assert (op.spec.row_bytes, op.spec.scale_bytes_per_token) == (64, 4)
    payload, scales = op.output_ports
    assert (payload.physical_bytes, scales.physical_bytes) == (stored * 64, stored * 4)
    assert payload.scale_bytes == scales.physical_bytes
    assert (payload.dtype, scales.dtype) == (DTypeCode.FP4_E2M1, DTypeCode.FP8_E8M0)
    assert op.spec.scale_plane == "e8m0_block1x32"
    program = spine.lower_kernel(op, plan.hardware_env).source
    assert program.total_work.mte2_aiv_bytes == tokens * (128 * 2 + 2 * 4)
    assert program.total_work.mte3_bytes == stored * (64 + 4)
    quant = next(k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l2.index_query_quantize")
    query_work = spine.lower_kernel(quant, plan.hardware_env).source.total_work
    assert [port.physical_bytes for port in quant.output_ports] == [tokens * 32 * 64, tokens * 32 * 4]
    assert query_work.mte3_bytes == tokens * 32 * (64 + 4)
    attn = next(k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l2.attn")
    assert isinstance(attn.spec, AttentionKernelSpec)
    assert attn.spec.visible_pairs() == sum(
        min(128, end) + min(512, end // 2) for end in range(context + 1, context + tokens + 1)
    )
    assert spine.evaluate(plan).subgraph_conservation.value.is_clean


def test_mxfp4_index_cache_keeps_data_and_scale_stores_separate() -> None:
    spec = CacheCommitKernelSpec(
        variant="index_cache_writer", state_plane="index_k", tokens=3, slot_count=3, row_bytes=64,
        cache_dtype=DTypeCode.MXFP4, scale_bytes_per_token=4, index_write_kind="mxfp4_quantize",
        index_input_rows=3, index_payload_width=128,
    )
    op = _op(
        "sparse_indexer", "_write_mxfp4_indexer_cache_kernel", "_write_mxfp4_indexer_cache_kernel",
        spec, launch="triton", inputs=(_port("key", (3, 128)), _port("slot_mapping", (3, 2), "int32")),
        outputs=(_port("key_cache", (3, 64), "uint8"), _port("scale_cache", (3, 4), "uint8")),
    )
    program = _program(op, _A5)
    stores = program.stages[-1].hbm_accesses
    assert {a.operand_port.value.value: a.logical_bytes for a in stores} == {"key_cache": 192, "scale_cache": 12}
    assert program.total_work.mte3_bytes == 204
    assert program.total_work.hbm_read_bytes == 3 * (128 * 2 + 2 * 4)


def test_query_descale_must_match_the_actual_quantizer_and_its_head_axis() -> None:
    scenario = resolve_scenario(SimulationSpec(
        model="deepseek-v4-flash", hardware=HardwareTarget(sku=_A3, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1), opt=OptimizationSpec(quant="bf16"),
        expert=ExpertOverrides(layers=3), admission_tier="structural_probe",
    ), enforce_production_admission=False)
    built = build_logical_graph(resolve_step(scenario, DecodeRequest(bs=2, ctx=527)))
    rank, nodes = built.nodes_by_rank[0]
    by_id = {n.op_id: n for n in nodes}
    node, = (n for n in nodes if n.layer_idx == 2 and n.semantic_kind == "indexer")
    produced = prepare_rank_inputs(rank, nodes).values
    inputs = resolve_inputs(node, node.data_deps, produced, by_id)
    producer = inputs[0].producer
    q, scale = produced[producer]
    paired = bind_indexer_v2_operands_logical(node, inputs, produced, rank, by_id)
    assert paired[0].producer == paired[3].producer == producer
    assert paired[1].logical_shape == (264, 128) and paired[4].logical_shape == (264,)
    with pytest.raises(ModelingError, match="query_producer_required"):
        bind_indexer_v2_operands_logical(node, inputs, {k: v for k, v in produced.items() if k != producer}, rank, by_id)
    with pytest.raises(ModelingError, match="query_descale_required"):
        bind_indexer_v2_operands_logical(node, inputs, {**produced, producer: (q,)}, rank, by_id)
    # Same bytes in a transposed plane do not constitute a per-head scale.
    corrupt: LoweringValue = replace(scale, logical_shape=(1, 128))
    bad = {**produced, producer: (q, corrupt)}
    with pytest.raises(ModelingError, match="descale_axes"):
        bind_indexer_v2_operands_logical(node, inputs, bad, rank, by_id)
    owner = by_id[inputs[-1].producer]
    with pytest.raises(ModelingError, match="key_descale_writer_required"):
        bind_indexer_v2_operands_logical(
            node, inputs, produced, rank, {**by_id, owner.op_id: replace(owner, control_deps=())},
        )


def test_a5_fp8_qli_consumes_the_quantizer_and_the_full_packed_history() -> None:
    scenario = resolve_scenario(SimulationSpec(
        model="deepseek-v3.2", hardware=HardwareTarget(sku=_A5, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1),
        opt=OptimizationSpec(quant="bf16", indexer_kv_dtype="fp8_e4m3"),
        expert=ExpertOverrides(layers=1), admission_tier="structural_probe",
    ), enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=2, ctx=527)))
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    rank, nodes = compiled.build_result.nodes_by_rank[0]
    by_id = {n.op_id: n for n in nodes}
    node, = (n for n in nodes if n.semantic_kind == "indexer")
    kernels = {op.occurrence_key[-1]: op for op in dict(plan.kernels_by_rank)[rank]}
    qli = kernels[node.op_id]
    assert qli.abi_binding.device_kernel_expansion == ("QuantLightningIndexerV2",)
    q, key, weights, qs, ks = qli.input_ports
    assert [p.port_name for p in qli.input_ports] == ["q", "k", "w", "q_descale", "k_descale"]
    assert q.dtype is key.dtype is DTypeCode.FP8_E4M3
    assert weights.dtype is qs.dtype is ks.dtype is DTypeCode.FP32
    assert q.producer_op_id == qs.producer_op_id
    assert (q.producer_port_name, qs.producer_port_name) == ("payload", "activation_scales")
    assert q.logical_shape == (2, 64, 128)
    assert weights.logical_shape == qs.logical_shape == (2, 64)
    assert qs.physical_bytes == 2 * 64 * 4
    assert key.logical_shape == (2 * 528, 128) and ks.logical_shape == (2 * 528,)
    assert key.physical_bytes + ks.physical_bytes == 2 * 528 * (128 + 4)

    produced = prepare_rank_inputs(rank, nodes).values
    inputs = resolve_inputs(node, node.data_deps, produced, by_id)
    owner = by_id[inputs[-1].producer]
    plane, = owner.ports.kv_ports
    assert plane.row_bytes == Slot.of(132)
    store = kernels[owner.op_id]
    x, slots = store.input_ports
    assert (x.logical_shape, x.dtype) == ((2, 128), DTypeCode.BF16)
    assert (slots.port_name, slots.logical_shape, slots.dtype) == ("slot_mapping", (2,), DTypeCode.INT32)
    cache, = store.output_ports
    assert (cache.physical_bytes, cache.scale_bytes, cache.scale_dtype) == (2 * 128, 2 * 4, DTypeCode.FP32)
    assert store.outputs[0].scale_bytes == cache.scale_bytes
    built = compiled.build_result
    spine = CanonicalOriginSpine(built.deployment, primitive_table=Slot.of(deployment_primitives(scenario)))
    program = spine.lower_kernel(store, plan.hardware_env).source
    assert program.total_work.mte2_aiv_bytes == 2 * (128 * 2 + 4)
    assert program.total_work.mte3_bytes == 2 * (128 + 4)
    assert [(a.operand_port.value.value, a.logical_bytes) for a in program.stages[-1].hbm_accesses] == [
        (cache.port_name, 256), (cache.port_name, 8),
    ]
    bad = replace(owner, ports=replace(owner.ports, kv_ports=(replace(plane, row_bytes=Slot.of(128)),)))
    with pytest.raises(ModelingError, match="packed_cache_row"):
        bind_indexer_v2_operands_logical(node, inputs, produced, rank, {**by_id, owner.op_id: bad})


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_real_indexer_operands_compressor_and_slot_scatter(sku: str) -> None:
    spec = SimulationSpec(
        model="deepseek-v4-flash",
        hardware=HardwareTarget(sku=sku, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin="nightly"),
        opt=OptimizationSpec(quant="bf16", graph_capture="full"),
        workload=WorkloadSpec(concurrency=2, prompt_tokens=512, output_tokens=16),
        expert=ExpertOverrides(layers=3),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=2, ctx=527)), evaluate=False)
    graph, plan = compiled.verified_program.graph, compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    kernels = {op.occurrence_key[3]: op for op in plan.kernels_by_rank[0][1]}
    source, = (n for n in graph.nodes_by_rank[0][1] if n.layer_idx == 2 and n.semantic_kind == "indexer")
    qli = kernels[source.op_id]
    assert qli.spec.kind == "sparse_indexer"
    assert qli.spec.visible_pairs() == 2 * (528 // 4)
    assert qli.spec.quant_v2_reduction.present == (sku == _A3)
    assert qli.spec.quant_v2_vector_reduction == (sku == _A5)
    assert [p.port_name for p in qli.input_ports] == ["q", "k", "w", "q_descale", "k_descale"]
    assert [p.logical_shape for p in qli.input_ports] == [(2, 64, 128), (264, 128), (2, 64), (2, 64), (264,)]
    # V4's query and key quantization mode belongs to the device adaptor.
    # The A5 vector epilogue consumes both the FP32 weights and FP32 scales.
    payload, scale = ((DTypeCode.INT8, DTypeCode.FP16) if sku == _A3
                      else (DTypeCode.FP8_E4M3, DTypeCode.FP32))
    assert [p.dtype for p in qli.input_ports] == [payload] * 2 + [scale] * 3
    work = source.execution.lowering.resource_work.value
    # Logical work already includes the device-specific head reduction.
    # Both the physical binding and lowered program must charge it once.
    qk = ((payload.value, 2 * 264 * 64 * 128),)
    reduction = ((DTypeCode.FP16, 2 * 264 * 64 * 16),) if sku == _A3 else ()
    assert work.aic_flops == qk + reduction
    assert work.total_aiv_ops == kernel_work_totals(qli)[1]
    assert abi_cube_work(qli) == qk + reduction
    program = _program(qli, sku)
    assert program.useful_flops.value == qk + reduction
    assert program.total_work.total_aic_flops >= sum(amount for _, amount in qk + reduction)
    if sku == _A3:
        vector = 2 * 64 * 17 + 2 * 264 + 264 * 9 + (2 * 512 - 264)
        assert kernel_work_totals(qli) == (2 * 264 * 64 * (128 + 16), vector)
        assert program.total_work.total_aiv_ops == vector
        physical_reduction = qli.spec.quant_v2_reduction.value
        corrupt = replace(physical_reduction, sentinel_fills=physical_reduction.sentinel_fills + 1)
        with pytest.raises(ValueError, match="reduction_disagrees_with_schedule"):
            _program(replace(qli, spec=replace(qli.spec, quant_v2_reduction=Slot.of(corrupt))), sku)
    else:
        assert kernel_work_totals(qli) == (2 * 264 * 64 * 128, 4 * 264 * 64 + 2 * 512)
    other = _A5 if sku == _A3 else _A3
    with pytest.raises(ValueError, match="reduction_arch_mismatch"):
        _program(qli, other)
    for suffix, width in (("", 1024), ("index_", 256)):
        pool = kernels[f"s0.l2.{suffix}compress_pool"]
        assert pool.spec.kind == "vector_norm" and pool.spec.variant == "compression_pool"
        assert [p.logical_shape for p in pool.input_ports] == [(2, width), (2, width)]
        for name in ("values", "gates"):
            proj = kernels[f"s0.l2.{suffix}compress_{name}"]
            assert proj.spec.kind == "matrix" and (proj.spec.m, proj.spec.k, proj.spec.n) == (2, 4096, width)
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    if sku == _A3:
        for name, width in (("index_cache_store", 128), ("index_scale_store", 2)):
            store = kernels[f"s0.l2.{name}"]
            slots, = (p for p in store.input_ports if p.port_name == "slot_mapping")
            assert (slots.logical_shape, slots.dtype) == ((2, 2), DTypeCode.INT32)
            scatter = spine.lower_kernel(store, plan.hardware_env).source
            assert scatter.total_work.mte2_aiv_bytes == 2 * (width + 8)
            assert scatter.total_work.mte3_bytes == 2 * width
    else:
        # indexer_compress_epilog_v2 reads one flat slot and one BF16 row,
        # then writes the E4M3 payload and its FP32 scale into the same page.
        assert "s0.l2.index_scale_store" not in kernels
        store = kernels["s0.l2.index_cache_store"]
        assert store.abi_binding.device_kernel_expansion == ("IndexerCompressEpilogV2",)
        assert store.abi_binding.abi_verification_basis == "range_inferred_shipping"
        assert store.abi_binding.abi_id == "IndexerCompressEpilogV2"
        assert store.abi_binding.aclnn_symbol == "_C_ascend.indexer_compress_epilog_v2"
        assert store.logical_attrs.source.value.revision.startswith("a28bbccfd")
        slots, = (p for p in store.input_ports if p.port_name == "slot_mapping")
        assert (slots.logical_shape, slots.dtype) == ((2,), DTypeCode.INT32)
        epilogue = spine.lower_kernel(store, plan.hardware_env).source
        assert epilogue.total_work.mte2_aiv_bytes == 2 * (128 * 2 + 4)
        assert epilogue.total_work.mte3_bytes == 2 * (128 + 4)
        assert qli.input_ports[3].producer_op_id == qli.input_ports[0].producer_op_id
        assert qli.input_ports[3].producer_port_name == "activation_scales"
        assert qli.input_ports[4].producer_kind == "persistent_buffer"
        with pytest.raises(ModelingError, match="packed_index_slot_mismatch"):
            replace(store, input_ports=(*store.input_ports[:-1], replace(slots, dtype=DTypeCode.INT64)))
        wrong_scale = replace(qli.input_ports[-1], dtype=DTypeCode.FP16)
        with pytest.raises(ModelingError, match="indexer_launch_shape_mismatch"):
            replace(qli, input_ports=(*qli.input_ports[:-1], wrong_scale))


@pytest.mark.parametrize(("sku", "dtype"), ((_A3, "bf16"), (_A5, "int8")))
def test_v4_weighted_indexer_rejects_incompatible_explicit_keys(sku: str, dtype: str) -> None:
    spec = SimulationSpec(
        model="deepseek-v4-flash", hardware=HardwareTarget(sku=sku, num_devices=1),
        opt=OptimizationSpec(quant="bf16", indexer_kv_dtype=dtype),
        expert=ExpertOverrides(layers=3), admission_tier="structural_probe",
    )
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_INDEXER_DTYPE_ISA_UNSUPPORTED") as err:
        resolve_scenario(spec, enforce_production_admission=False)
    assert err.value.field_path == "opt.indexer_kv_dtype" and err.value.offending_value == dtype


def test_v4_rc1_packed_prefill_counts_completed_groups_per_sequence() -> None:
    spec = SimulationSpec(
        model="deepseek-v4-flash", hardware=HardwareTarget(sku=_A5, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin="v0.34.0rc1@f76408ca"),
        workload=WorkloadSpec(concurrency=2, prompt_tokens=7, output_tokens=1),
        opt=OptimizationSpec(quant="bf16"), expert=ExpertOverrides(layers=3),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, PrefillRequest(bs=2, prompt_len=7))
    compiled = admit_and_compile_step(step, evaluate=False)
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    store, = (op for op in plan.kernels_by_rank[0][1] if op.abi_binding.device_kernel_expansion == ("IndexerCompressEpilogV2",))
    assert store.logical_attrs.source.value.revision.startswith("f76408ca")
    assert store.spec.kind == "cache_commit" and store.spec.tokens == 2 * (7 // 4)
    assert store.spec.slot_count == 2 and store.input_ports[-1].physical_bytes == 8
    assert sum(p.physical_bytes for p in store.output_ports) == 2 * (128 + 4)
    program = _program(store, _A5)
    assert program.total_work.mte2_aiv_bytes == 2 * (128 * 2 + 4)
    assert program.total_work.mte3_bytes == 2 * (128 + 4)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_mxfp4_indexer_masks_both_strided_planes_and_preserves_leading_axes() -> None:
    torch, _ = require_live_npu()
    ordinal = torch.npu.current_device()
    require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    from vllm_ascend.ops.triton.quantize_mxfp4_indexer import (
        quantize_mxfp4_indexer,
        write_mxfp4_indexer_cache,
    )

    device = torch.device("npu", ordinal)
    # Four groups of (+6, -6) at scales 1, 2, 4, 8 respectively.
    row = [v for scale in (1, 2, 4, 8) for _ in range(16) for v in (6 * scale, -6 * scale)]
    x = torch.tensor([row] * 4, dtype=torch.bfloat16, device=device)
    packed, exponents = quantize_mxfp4_indexer(x.view(2, 2, 128))
    assert packed.shape == (2, 2, 64) and exponents.shape == (2, 2, 4)
    assert (packed.cpu() == 0xF7).all()
    assert exponents.cpu().view(4, 4).tolist() == [[127, 128, 129, 130]] * 4
    pages = torch.full((2, 128, 1, 68), 0xA5, dtype=torch.uint8, device=device)
    slots = torch.tensor([[0, 3], [-1, 3], [0, -1], [1, 12]], dtype=torch.int32, device=device)
    write_mxfp4_indexer_cache(x, slots, pages[..., :64], pages[..., 64:])
    torch.npu.synchronize()
    expected = torch.full((2, 128, 1, 68), 0xA5, dtype=torch.uint8)
    for page, slot in ((0, 3), (1, 12)):
        expected[page, slot, 0, :64] = 0xF7
        expected[page, slot, 0, 64:] = torch.tensor([127, 128, 129, 130], dtype=torch.uint8)
    assert torch.equal(pages.cpu(), expected)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_indexer_compress_epilog_writes_disjoint_payload_and_scale_regions() -> None:
    """Layout 2 stores all keys before the FP32 scales within each cache page."""
    torch, _ = require_live_npu()
    ordinal = torch.npu.current_device()
    require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu", ordinal)
    cache = torch.full((2, 128, 1, 132), 0xA5, dtype=torch.uint8, device=device)
    selected = (3, 130, 91)
    slots = torch.tensor(selected, dtype=torch.int32, device=device)
    rows = torch.tensor((1.0, -2.0, 4.0), dtype=torch.bfloat16).view(3, 1).expand(3, 128).contiguous()
    torch.ops._C_ascend.indexer_compress_epilog_v2(cache, rows.to(device), slots, 2)
    torch.npu.synchronize()
    pages = cache.cpu().view(2, -1)
    data = pages[:, :128 * 128].contiguous().view(256, 128)
    scales = pages[:, 128 * 128:].contiguous().view(256, 4)
    untouched = [row for row in range(256) if row not in selected]
    assert (data[untouched] == 0xA5).all() and (scales[untouched] == 0xA5).all()
    keys = data[list(selected)].view(torch.float8_e4m3fn).float()
    factors = scales[list(selected)].view(torch.float32)
    torch.testing.assert_close(keys * factors, rows.float())


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_fp8_index_query_retains_one_fp32_scale_per_token_head() -> None:
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    rows = torch.arange(1, 129, dtype=torch.bfloat16, device=torch.device("npu", ordinal))
    source = rows[:, None].expand(128, 128).contiguous()
    payload, scales = torch_npu.npu_dynamic_quant(source, dst_type=torch.float8_e4m3fn)
    assert payload.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    assert scales.numel() == 2 * 64
    restored = payload.float().view(2, 64, 128) * scales.view(2, 64, 1)
    torch.testing.assert_close(restored, source.float().view(2, 64, 128))


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_indexer_only_selects_valid_keys() -> None:
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    query = torch.ones((1, 64, 128), dtype=torch.bfloat16, device=device)
    weights = torch.ones((1, 64), dtype=torch.bfloat16, device=device)
    keys = torch.ones((2048, 1, 128), dtype=torch.bfloat16, device=device)
    lengths = torch.tensor([1], dtype=torch.int32, device=device)
    for valid in (2047, 2048):
        indices, *_ = torch_npu.npu_lightning_indexer(
            query, keys, weights, actual_seq_lengths_query=lengths,
            actual_seq_lengths_key=torch.tensor([valid], dtype=torch.int32, device=device),
            layout_query="TND", layout_key="TND", sparse_count=2048, sparse_mode=0,
        )
        result = indices.flatten().sort().values
        assert result.numel() == 2048
        assert torch.equal(result[-valid:], torch.arange(valid, device=device, dtype=torch.int32))
        assert torch.all(result[:-valid] == -1)
