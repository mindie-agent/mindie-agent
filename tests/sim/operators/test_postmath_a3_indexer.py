# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Arch22 LightningIndexer split ownership, traffic conservation and replay."""

from __future__ import annotations

import os
from dataclasses import replace
from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.catalog.hardware_family import normalize_hw_family
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import (
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import (
    SPARSE_INDEXER_LEAF,
    _arch22_owner_ranges,
    _arch22_ub_tile,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_CONTEXTS = (4096, 32768, 131072)
_FAMILY: KernelFamily = "sparse_indexer"


@pytest.fixture(scope="module")
def a3_hardware() -> ResolvedHardwareEnv:
    return resolve_hardware_env(_A3)


def _decode(batch: int, context: int) -> SparseIndexerKernelSpec:
    return SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=batch, query_tokens=batch,
        request_spans=((1, context),) * batch, scanned_rows=context,
        index_heads=64, index_dim=128, topk_items=2048, query_dtype=DTypeCode.BF16, cache_dtype=DTypeCode.BF16,
    )


def _port(name: str, dtype: str | DTypeCode, items: int) -> TensorPortContract:
    dtype_code = parse_dtype_code(dtype)
    size = ceil(items * dtype_bytes(dtype_code))
    return TensorPortContract(name, "ND", dtype_code, (items,), (items,), size, size)


def _op(
    spec: SparseIndexerKernelSpec, *, implementation: str = symbols.LightningIndexer, score_dtype: str = "",
) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(
        implementation, implementation, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    items = spec.query_tokens * spec.topk_items
    outputs: tuple[TensorPortContract, ...] = (_port("sparse_indices", "int32", items),)
    if score_dtype:
        outputs += (_port("candidate_scores", score_dtype, items),)
    pages = (spec.scanned_rows + spec.page_size - 1) // spec.page_size
    return PhysicalKernelOp(
        (0, 0, 0, _FAMILY), (_FAMILY,), _FAMILY, binding, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=(
            _port("query", spec.query_dtype, spec.query_tokens * spec.index_heads * spec.index_dim),
            _port("key", spec.cache_dtype, spec.batch_size * spec.scanned_rows * spec.index_dim),
            _port("weights", spec.head_weight_dtype, spec.query_tokens * spec.index_heads),
            _port("block_table", "int32", spec.batch_size * pages),
        ),
        output_ports=outputs,
    )


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
    return SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)


def _stage(program: LeafExecutionProgram, name: str) -> LeafStageSpec:
    stage, = (stage for stage in program.stages if stage.stage_id == name)
    return stage


def _replay_us(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, program: LeafExecutionProgram) -> float:
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw).start(engine, "index", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    return done.time * 1000


@pytest.mark.tier0
@pytest.mark.parametrize("batch", (1, 16, 64))
def test_a3_decode_replay_and_compulsory_traffic(a3_hardware: ResolvedHardwareEnv, batch: int) -> None:
    arch = a3_hardware.microarch.value
    assert (arch.aic_count, arch.aiv_count) == (24, 48)
    timings = []
    for context in _CONTEXTS:
        spec = _decode(batch, context)
        op = _op(spec)
        program = _program(op, a3_hardware)
        work = program.total_work
        stream = _stage(program, "scan_score_tiles")
        placement = {entry.pipe: entry.units for entry in stream.placement}
        # The CANN V1 tiler cuts 512-key panels and partitions the total
        # panel count contiguously. A single S1 row runs on sub-block 0.
        panels = context // 512
        used = min(batch * panels, arch.aic_count)
        assert placement["aic"] == tuple(range(used))
        assert placement["aiv"] == tuple(range(0, used * 2, 2))
        assert work.total_aic_flops == 2 * batch * context * spec.index_heads * spec.index_dim
        assert work.fixpipe_bytes == batch * context * spec.index_heads * 4
        assert work.hbm_read_bytes == batch * (context * 256 + context // spec.page_size * 4 + 64 * (256 + 2))
        assert work.hbm_write_bytes == batch * spec.topk_items * 4
        assert work.l2_bytes >= 2 * work.fixpipe_bytes
        assert work.mte2_aiv_bytes >= work.fixpipe_bytes
        assert work.mte1_bytes <= work.mte2_aic_bytes
        # Establish split rows independently by mapping all panel ordinals
        # to their rank in the even division of work over the active cubes.
        quota, remainder = divmod(panels * batch, used)
        owners = tuple(core for core in range(used) for _ in range(quota + (core < remainder)))
        fragments = [len(set(owners[i:i + panels])) for i in range(0, len(owners), panels)]
        split = [count for count in fragments if count > 1]
        merge = _stage(program, "merge_index_topk")
        assert len(merge.placement[0].units) == len(split)
        pairs, descriptors = merge.hbm_accesses
        assert pairs.logical_bytes == sum(split) * 2048 * 8
        assert descriptors.logical_bytes == sum(split) * 16 * 8
        assert work.mte3_bytes == work.hbm_write_bytes + pairs.logical_bytes + descriptors.logical_bytes
        # The V1 workspace reserves a double-buffered 8-query FP32 ring
        # per productive AIC, even when a single lane touches each panel.
        ring = used * 2 * 8 * 64 * 512 * 4
        assert program.memory_delta.workspace_peak_bytes == ring + pairs.logical_bytes + descriptors.logical_bytes
        timings.append(_replay_us(op, a3_hardware, program))
    assert 0 < timings[0] < timings[1] < timings[2], timings


@pytest.mark.tier0
def test_owner_ranges_preserve_order_and_include_the_tail() -> None:
    ranges = _arch22_owner_ranges(97, 48)
    assert ranges == (range(0, 32), range(32, 64), range(64, 96), range(96, 97))
    assert _arch22_owner_ranges(0, 48) == ()
    assert _arch22_owner_ranges(128, 1) == (range(128),)
    ranges = _arch22_owner_ranges(4096, 48)
    assert len(ranges) == 48
    assert tuple(row for owned in ranges for row in owned) == tuple(range(4096))


@pytest.mark.tier0
def test_short_requests_yield_unused_owners_to_long_requests(a3_hardware: ResolvedHardwareEnv) -> None:
    spec = replace(_decode(3, 4096), request_spans=((1, 0), (1, 1), (1, 4096)))
    program = _program(_op(spec), a3_hardware)
    stream = _stage(program, "scan_score_tiles")
    placement = {entry.pipe: entry.units for entry in stream.placement}
    # One panel for the short row, eight panels for the long one.
    assert placement["aiv"] == tuple(range(0, 18, 2))
    merge = _stage(program, "merge_index_topk")
    assert len(merge.placement[0].units) == 1
    assert merge.hbm_accesses[0].logical_bytes == 8 * 2048 * 8


@pytest.mark.tier0
def test_split_and_merge_use_the_assigned_stream_cores(a3_hardware: ResolvedHardwareEnv) -> None:
    op = _op(_decode(1, 4096))
    baseline = _program(op, a3_hardware)
    overlap = StreamOverlapContract(0, "compute_main", aic_core_partition=(3, 5), aiv_core_partition=(6, 7, 10, 11))
    program = _program(replace(op, stream_overlap=Slot.of(overlap)), a3_hardware)
    stream = _stage(program, "scan_score_tiles")
    placement = {entry.pipe: entry.units for entry in stream.placement}
    assert placement["aic"] == placement["fixpipe"] == (3, 5)
    assert placement["aiv"] == placement["mte3"] == (6, 10)
    unpaired = replace(overlap, aiv_core_partition=(6, 7, 11))
    with pytest.raises(ValueError, match="indexer_paired_vector_partition_incomplete"):
        _program(replace(op, stream_overlap=Slot.of(unpaired)), a3_hardware)
    assert _stage(program, "merge_index_topk").placement[0].units == (6,)
    assert _stage(program, "store_index_output").placement[0].units == (6,)
    assert stream.latency_ms > _stage(baseline, "scan_score_tiles").latency_ms
    assert program.total_work.total_aic_flops == baseline.total_work.total_aic_flops


@pytest.mark.tier0
def test_ub_capacity_rounds_down_and_fails_closed(a3_hardware: ResolvedHardwareEnv) -> None:
    arch = a3_hardware.microarch.value
    spec = _decode(1, 4096)
    tile = _arch22_ub_tile(spec, arch)
    fixed = 2 * align_up(spec.topk_items, 32) * 8 + 4 * 32 * 8 + 2 * spec.index_heads * 2
    per_row = 2 * ((spec.index_heads + 1) * 4 + 8)
    assert tile % 32 == 0
    assert fixed + per_row * tile <= arch.ub_bytes < fixed + per_row * (tile + 32)
    assert _arch22_ub_tile(replace(spec, s2_tile_size=95), arch) == 64
    with pytest.raises(ValueError, match="^sparse_indexer_topk_ub_capacity$"):
        _program(_op(replace(spec, s2_tile_size=31)), a3_hardware)
    restricted_ub = replace(arch, ub_bytes=fixed + per_row * 32 - 1)
    with pytest.raises(ValueError, match="^sparse_indexer_topk_ub_capacity$"):
        _program(_op(spec), replace(a3_hardware, microarch=Slot.of(restricted_ub)))


@pytest.mark.tier0
@pytest.mark.parametrize("layout", ("PA_BSND", "PA_NZ"))
def test_compressed_causal_tails_and_paged_key_alignment(a3_hardware: ResolvedHardwareEnv, layout: StorageFormat) -> None:
    spec = replace(
        _decode(6, 68), batch_size=2, request_spans=((4, 3), (2, 137)), compress_ratio=2,
        block_size=16, page_size=3, index_heads=4, index_dim=16, topk_items=64,
        layout_key=layout,
    )
    program = _program(_op(spec), a3_hardware)
    sector = a3_hardware.microarch.value.l2_sector_bytes
    stream = _stage(program, "scan_score_tiles")
    key, = (access for access in stream.hbm_accesses if access.operand_port == Slot.of(PortName("key")))
    pages, = (access for access in stream.hbm_accesses if access.operand_port == Slot.of(PortName("block_table")))
    visible = (0, 0, 1, 1, 68, 68)
    pairs = sum(visible)
    assert key.logical_bytes == pairs * 32
    assert key.aligned_bytes == (2 + 2 * 23) * sector
    assert key.miss_bytes == (1 + 23) * sector
    assert pages.logical_bytes == (1 + 23) * 4
    assert program.useful_flops.value == (("bf16", 2 * pairs * 4 * 16),)
    assert program.total_work.total_aic_flops == 2 * sum(align_up(width, 16) for width in visible) * 16 * 16
    assert program.total_work.mte1_bytes == 8 * 4 * 16 * 2 + pairs * 32
    merge, = _stage(program, "merge_index_topk").hbm_accesses
    assert merge.logical_bytes == 2 * (32 + 32 + 4) * 8
    assert merge.hit_bytes == merge.aligned_bytes
    assert program.total_work.hbm_write_bytes == 6 * spec.topk_items * 4
    noncausal = _program(_op(replace(spec, causal=False)), a3_hardware)
    assert noncausal.useful_flops.value == (("bf16", 2 * (4 + 2 * 68) * 4 * 16),)


@pytest.mark.tier0
@pytest.mark.parametrize(("return_values", "score_dtype", "score_bytes"), (
    (True, "fp32", 4), (True, "bf16", 2), (False, "bf16", 2), (True, "", 4), (False, "", 0),
))
def test_score_output_dtypes(
    a3_hardware: ResolvedHardwareEnv, return_values: bool, score_dtype: str, score_bytes: int,
) -> None:
    spec = replace(_decode(1, 17), topk_items=32, return_values=return_values)
    program = _program(_op(spec, score_dtype=score_dtype), a3_hardware)
    assert tuple(stage.stage_id for stage in program.stages) == ("scan_score_tiles", "store_index_output")
    output = _stage(program, "store_index_output").hbm_accesses
    score_port = Slot.of(PortName("candidate_scores")) if score_dtype else EMPTY_SLOT
    scores = ((score_port, spec.topk_items * score_bytes),) if score_bytes else ()
    assert tuple((access.operand_port, access.logical_bytes) for access in output) == (
        (Slot.of(PortName("sparse_indices")), spec.topk_items * 4), *scores,
    )
    assert program.total_work.hbm_write_bytes == spec.topk_items * (4 + score_bytes)
    assert program.total_work.mte3_bytes == program.total_work.hbm_write_bytes


@pytest.mark.tier0
def test_ring_residency_requires_space_for_active_keys(a3_hardware: ResolvedHardwareEnv) -> None:
    spec = replace(_decode(1, 4096), layout_key="TND")
    op = _op(spec)
    arch = a3_hardware.microarch.value
    program = _program(op, a3_hardware)
    merge_bytes = sum(access.aligned_bytes for access in _stage(program, "merge_index_topk").hbm_accesses)
    # Only 1/8 of each reserved S1 panel has a live score for a B1 decode.
    touched = spec.scanned_rows * spec.index_heads * 4
    l2_boundary = touched + spec.scanned_rows * spec.index_dim * 2
    for capacity in (l2_boundary - 1, l2_boundary, l2_boundary + merge_bytes):
        hw = replace(a3_hardware, microarch=Slot.of(replace(arch, l2_bytes=capacity, l2_effective_fraction=1)))
        program = _program(op, hw)
        handoff, = (access for access in _stage(program, "scan_score_tiles").hbm_accesses
                    if access.copy_pipe == "fixpipe")
        merged = _stage(program, "merge_index_topk").hbm_accesses
        assert handoff.hit_bytes == (handoff.aligned_bytes if capacity >= l2_boundary else 0)
        assert sum(a.hit_bytes for a in merged) == (merge_bytes if capacity >= l2_boundary + merge_bytes else 0)
        assert program.total_work.mte3_bytes == merge_bytes + spec.topk_items * 4
        assert program.total_work.hbm_write_bytes == handoff.miss_bytes + sum(a.miss_bytes for a in merged) + spec.topk_items * 4


@pytest.mark.tier0
def test_a5_preserves_native_and_quant_prefill_schedules() -> None:
    hw = resolve_hardware_env(_A5)
    assert hw.microarch.value.has_l0c_to_ub
    spec = _decode(1, 4096)
    native = _program(_op(spec), hw)
    assert tuple(stage.stage_id for stage in native.stages) == (
        "scan_score_tiles", "load_scores", "select_topk", "store_index_output",
    )
    assert native.memory_delta.workspace_peak_bytes == spec.scanned_rows * 4
    assert native.total_work.fixpipe_bytes == spec.scanned_rows * spec.index_heads * 4
    quant_spec = replace(spec, query_dtype=DTypeCode.INT8, cache_dtype=DTypeCode.INT8)
    quant = _program(_op(quant_spec, implementation=symbols.QuantLightningIndexerV2), hw)
    assert tuple(stage.stage_id for stage in quant.stages) == (
        "quant_score_select", "scores_ready", "merge_index_topk", "store_index_output",
    )
    assert {p.pipe: p.units for p in native.stages[0].placement}["aic"] == (0,)
    assert {p.pipe: p.units for p in quant.stages[0].placement}["aic"] == tuple(range(32))
    # QLIV2 pads the lone S1 query to 2*G at the L1/L0 boundary.
    useful = 2 * spec.scanned_rows * spec.index_heads * spec.index_dim
    assert quant.total_work.aic_flops == ((DTypeCode.INT8, 2 * useful),)
    assert quant.useful_flops.value == ((DTypeCode.INT8, useful),)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_lightning_indexer_merges_tied_candidates_across_s2() -> None:
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    assert normalize_hw_family(torch.npu.get_device_name(ordinal)) in {"a3", "a5"}
    device = torch.device("npu", ordinal)
    spec = _decode(1, _CONTEXTS[0])
    query = torch.ones((1, spec.index_heads, spec.index_dim), device=device, dtype=torch.bfloat16)
    weights = torch.ones((1, spec.index_heads), device=device, dtype=torch.bfloat16)
    rows = torch.arange(spec.scanned_rows, device=device, dtype=torch.int32)
    key = rows.remainder(2).to(torch.bfloat16).view(-1, 1, 1).expand(-1, 1, spec.index_dim).contiguous()
    lengths = {
        "actual_seq_lengths_query": torch.tensor([1], dtype=torch.int32, device=device),
        "actual_seq_lengths_key": torch.tensor([spec.scanned_rows], dtype=torch.int32, device=device),
    }
    for _ in range(2):
        indices, *_ = torch_npu.npu_lightning_indexer(
            query, key, weights, **lengths,
            layout_query="TND", layout_key="TND", sparse_count=spec.topk_items, sparse_mode=0,
        )
        assert indices.dtype == torch.int32
        assert torch.equal(indices.flatten().sort().values, rows[1::2])
