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
from math import prod

import pytest
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.hub_contracts import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    LeafKernelSpec,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, TensorPortContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.sparse_indexer import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.sparse_indexer.scheduling import index_schedule
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import dtype_bytes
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
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_EMPTY_ATTRS = LogicalOpAttributes()


def _port(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    dtype_code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(dtype_code))
    return TensorPortContract(name, "ND", dtype_code, shape, shape, size, size)


def _op(
    family: str,
    impl: str,
    symbol: str,
    spec: LeafKernelSpec,
    *,
    launch: str = "aclnn",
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
        assert program.total_work.aic_flops == (("int8", 2 * padded * 64 * 128),)
        assert program.memory_delta.workspace_peak_bytes == ((rows + 127) // 128) * 128 * 2
    assert all(a.aligned_bytes == a.hit_bytes + a.miss_bytes for a in accesses)


def test_split_s2_prefetch_is_not_an_extra_score_or_a_second_dram_scan() -> None:
    program = _program(_quantized(4096), _A5)
    score, sync, merge, _ = program.stages
    assert sync.stage_id == "scores_ready"
    assert {p.pipe: p.units for p in score.placement}["aic"] == tuple(range(32))
    key, = (a for a in score.hbm_accesses if a.operand_port.present and a.operand_port.value.value == "k")
    # Each 128-row task can prefetch a second panel except at the end.
    assert key.logical_bytes == (2 * 4096 - 128) * 128
    assert key.miss_bytes == 4096 * 128
    assert score.work.mte1_bytes == 32 * 64 * 128 + 4096 * 128
    assert score.work.aic_flops == (("int8", 2 * 4096 * 64 * 128),)
    # 16-bit ranking keys and 32-bit global indices, exactly one merge.
    assert sum(a.logical_bytes for a in merge.hbm_accesses) == 32 * 512 * (2 + 4)
    assert program.memory_delta.workspace_peak_bytes == 4096 * 2 + 32 * 512 * (2 + 4)


@pytest.mark.parametrize("dtype, payload", ((DTypeCode.MXFP4, 64), (DTypeCode.MXFP8, 128)))
def test_load2dmx_scales_are_one_e8m0_per_group(dtype: DTypeCode, payload: int) -> None:
    score = _program(_quantized(128, dtype=dtype), _A5).stages[0]
    assert score.work.mte1_bytes == (64 + 128) * (payload + 4)
    assert sum(a.logical_bytes for a in score.hbm_accesses if a.copy_pipe == "mte2_aic") == score.work.mte1_bytes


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
    bridge = compiled.build_result.bridge
    spine = CanonicalOriginSpine(bridge.case, primitive_table=Slot.of(bridge.primitive_table))
    plan = compiled.physical_plan
    op = next(op for op in plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l2.index_store")
    assert isinstance(op.spec, CacheCommitKernelSpec)
    assert (op.spec.index_input_rows, op.spec.slot_count, op.spec.tokens) == (tokens, tokens, stored)
    assert (op.spec.row_bytes, op.spec.scale_bytes_per_token) == (64, 4)
    payload, scales = op.output_ports
    assert (payload.physical_bytes, scales.physical_bytes) == (stored * 64, stored * 4)
    assert payload.scale_bytes == scales.physical_bytes
    program = spine.lower_kernel(op, plan.hardware_env).source
    assert program.total_work.mte2_aiv_bytes == tokens * (128 * 2 + 2 * 4)
    assert program.total_work.mte3_bytes == stored * (64 + 4)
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
    kernels = {op.occurrence_key[3]: op for op in plan.kernels_by_rank[0][1]}
    key = "s0.l2.quant_lightning_indexer_v2"
    qli = kernels[key]
    source = next(n for n in graph.nodes_by_rank[0][1] if n.op_id == key)
    assert qli.spec.kind == "sparse_indexer"
    assert qli.spec.visible_pairs() == 2 * (528 // 4)
    assert qli.spec.quant_v2_reduction.present == (sku == _A3)
    assert qli.spec.quant_v2_vector_reduction == (sku == _A5)
    assert [p.port_name for p in qli.input_ports] == ["q", "k", "w", "q_descale", "k_descale"]
    assert [p.logical_shape for p in qli.input_ports] == [(2, 64, 128), (264, 128), (2, 64), (2, 64), (264,)]
    assert [p.dtype for p in qli.input_ports] == [DTypeCode.INT8] * 2 + [DTypeCode.FP16] * 3
    work = source.execution.lowering.resource_work.value
    assert work.aic_flops == (("int8", 2 * 264 * 64 * 128),) + ((("fp16", 2 * 264 * 64 * 16),) if sku == _A3 else ())
    assert _program(qli, sku).total_work.total_aic_flops >= work.total_aic_flops
    other = _A5 if sku == _A3 else _A3
    with pytest.raises(ValueError, match="reduction_arch_mismatch"):
        _program(qli, other)
    for suffix, width in (("", 1024), ("index_", 256)):
        pool = kernels[f"s0.l2.{suffix}compressor.native"]
        assert pool.spec.kind == "vector_norm" and pool.spec.variant == "compression_pool"
        assert [p.logical_shape for p in pool.input_ports] == [(2, width), (2, width)]
        for name in ("values", "gates"):
            proj = kernels[f"s0.l2.{suffix}compress_{name}"]
            assert proj.spec.kind == "matrix" and (proj.spec.m, proj.spec.k, proj.spec.n) == (2, 4096, width)
    for name, width in (("index_store", 128), ("index_scale_store", 2)):
        scatter = _program(kernels[f"s0.l2.{name}"], sku)
        assert scatter.total_work.mte2_aiv_bytes == 2 * (width + 8)
        assert scatter.total_work.mte3_bytes == 2 * width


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
