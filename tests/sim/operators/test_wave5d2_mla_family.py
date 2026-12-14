# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5D2 MLA family transfers and physical operand identity."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import DirectionalHbmAccess, LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    LeafKernelSpec,
    MlaParams,
    MlaPrologParams,
    PagedAttentionParams,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mla.leaf import MLA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import MLA_PROLOG_LEAF
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    PAGED_MLA_LEAF,
    Dispatch,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_host_v2 import source_dispatch
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.schema.common import ModelingError, align_up

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _port(name: str, size: int = 256) -> TensorPortContract:
    return TensorPortContract(name, "ND", DTypeCode.BF16, (size // 2,), (size // 2,), size, size)


def _op(
    family: str, implementation: str, symbol: str, spec: LeafKernelSpec,
    *, inputs: tuple[TensorPortContract, ...], outputs: tuple[TensorPortContract, ...],
) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, binding, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs,
    )


def _accesses(program: LeafExecutionProgram, stage_prefix: str) -> tuple[DirectionalHbmAccess, ...]:
    accesses = tuple(
        access for stage, _ in program.stage_runs() if stage.stage_id.startswith(stage_prefix)
        for access in stage.hbm_accesses
    )
    assert accesses, stage_prefix
    return accesses


def _ports(accesses: tuple[DirectionalHbmAccess, ...]) -> set[Slot[PortName]]:
    return {access.operand_port for access in accesses}


def _named(*names: str) -> set[Slot[PortName]]:
    return {Slot.of(PortName(name)) for name in names}


def _assert_directional_ports(op: PhysicalKernelOp, program: LeafExecutionProgram) -> None:
    ports = {
        "read": _named(*(port.port_name for port in op.input_ports)) | {EMPTY_SLOT},
        "write": _named(*(port.port_name for port in op.output_ports)) | {EMPTY_SLOT},
    }
    for stage, _ in program.stage_runs():
        reads = tuple(access for access in stage.hbm_accesses if access.direction == "read")
        writes = tuple(access for access in stage.hbm_accesses if access.direction == "write")
        assert _ports(reads) <= ports["read"]
        assert _ports(writes) <= ports["write"]


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_mla_decode_binds_query_cache_and_output_by_role(sku: str) -> None:
    spec = AttentionKernelSpec(
        variant="mla_decode", num_q_heads=8, sequences=((1, 129),), return_lse=True,
        mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(block_table_cols=2)),
    )
    op = _op(
        "mla", "mla_decode", symbols.FusedInferAttentionScore, spec,
        inputs=tuple(_port(name) for name in ("key_rope", "block_table", "query_rope", "key", "query")),
        outputs=(_port("lse"), _port("output")),
    )
    program = MLA_DESCRIPTOR.kernel.build_program(op, resolve_hardware_env(sku))
    assert _ports(_accesses(program, "attention_fetch")) == _named("query", "query_rope", "key", "key_rope", "block_table")
    assert _ports(_accesses(program, "attention_output")) == _named("output", "lse")
    assert program.useful_flops.value == (("bf16", 2 * 129 * 8 * (576 + 512)),)
    _assert_directional_ports(op, program)


def test_chunked_mla_history_keeps_projection_and_merge_workspace_unbound() -> None:
    spec = AttentionKernelSpec(
        variant="mla_prefill", phase="prefill", query_tokens=2, num_q_heads=8, sequences=((2, 130),),
        mla=Slot.of(MlaParams(512, absorbed=False, chunked_history_load=True)), return_lse=True,
    )
    op = _op(
        "mla", "mla_prefill", symbols.FusedInferAttentionScore, spec,
        inputs=tuple(_port(name) for name in ("query", "key", "key_rope", "block_table", "weight_kv_b")),
        outputs=(_port("output"), _port("lse")),
    )
    program = MLA_DESCRIPTOR.kernel.build_program(op, resolve_hardware_env(_A3))
    assert _ports(_accesses(program, "history_gather")) == _named("key", "key_rope", "block_table") | {EMPTY_SLOT}
    assert _ports(_accesses(program, "kv_b_history")) == _named("weight_kv_b") | {EMPTY_SLOT}
    assert _ports(_accesses(program, "merge_lse")) == _named("output", "lse") | {EMPTY_SLOT}
    _assert_directional_ports(op, program)


def test_paged_mla_binds_fetch_and_commit_but_leaves_split_records_unbound() -> None:
    spec = AttentionKernelSpec(
        variant="paged_mla", num_q_heads=8, sequences=((1, 513),),
        mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(kv_splits=3, block_table=((0, 1, 2, 3, 4),))),
    )
    op = _op(
        "paged_mla", "paged_mla_attention", symbols.FusedInferAttentionScore, spec,
        inputs=tuple(_port(name) for name in ("block_table", "query", "indices", "kv_cache", "query_rope")),
        outputs=(_port("output"),),
    )
    program = PAGED_MLA_LEAF.kernel.build_program(op, resolve_hardware_env(_A3))
    assert _ports(_accesses(program, "fetch")) == _named("query", "query_rope", "indices", "block_table", "kv_cache")
    assert _ports(_accesses(program, "commit")) == _named("output")
    assert _ports(_accesses(program, "split_store")) == _ports(_accesses(program, "split_merge")) == {EMPTY_SLOT}
    assert program.memory_delta.workspace_peak_bytes > 0
    _assert_directional_ports(op, program)


def test_flash_mla_pipeline_keeps_metadata_out_of_the_repeated_cache_load() -> None:
    spec = AttentionKernelSpec(
        variant="flash_mla", num_q_heads=8, sequences=((1, 513),),
        mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(block_table=((0, 1, 2, 3, 4),))),
    )
    op = _op(
        "paged_mla", "flash_mla_tnd_pa_bbnd_ntd", symbols.FlashMla, spec,
        inputs=(_port("query"), _port("block_table"), _port("kv_cache")),
        outputs=(_port("output"),),
    )
    program = PAGED_MLA_LEAF.kernel.build_program(op, resolve_hardware_env(_A5))
    assert _ports(_accesses(program, "inputs")) == _named("query", "block_table")
    assert _ports(_accesses(program, "fetch")) == _named("kv_cache")
    assert _ports(_accesses(program, "commit")) == _named("output")
    for direction, total in (("read", program.total_work.hbm_read_bytes), ("write", program.total_work.hbm_write_bytes)):
        assert sum(access.miss_bytes * count for stage, count in program.stage_runs()
                   for access in stage.hbm_accesses if access.direction == direction) == total
    _assert_directional_ports(op, program)


def test_paged_mla_source_dispatch_validates_geometry_and_capacity() -> None:
    contexts = (129, 256)
    raw = source_dispatch(contexts, 8, 4, capacity=3)
    assert raw["native_host"]["ends"][-1] == [3, 0, 0]
    dispatch = Dispatch.parse(raw, contexts, 8)
    assert dispatch is not None
    assert sum(tiles for owner in dispatch.jobs() for _, _, tiles, _ in owner) == 5
    with pytest.raises(ModelingError, match="paged_mla_dispatch_geometry_mismatch"):
        Dispatch.parse(raw, (129, 257), 8)


def test_paged_mla_binds_original_and_compressed_banks_independently() -> None:
    spec = AttentionKernelSpec(
        variant="mqsmla_v41", num_q_heads=8, sequences=((1, 4),), mla=Slot.of(MlaParams(512)),
        paged=Slot.of(PagedAttentionParams(ori_bank_tokens=2, cmp_bank_tokens=2, bank_page_map=((0,), (0,)))),
    )
    op = _op(
        "paged_mla", "cann_mixed_quant_sparse_flash_mla", symbols.MixedQuantSparseFlashMla, spec,
        inputs=tuple(_port(name) for name in ("cmp_kv", "ori_kv", "query", "cmp_block_table", "ori_block_table")),
        outputs=(_port("output"),),
    )
    program = PAGED_MLA_LEAF.kernel.build_program(op, resolve_hardware_env(_A5))
    fetch = _accesses(program, "fetch")
    fetch_reads = tuple(access for access in fetch if access.direction == "read")
    fetch_writes = tuple(access for access in fetch if access.direction == "write")
    bank_ports = _named("ori_kv", "cmp_kv")
    # WB-04 A5 MQSMLA: BF16 banks use D_QK=512 (2048 B/2 tok), gather 2 sparse compressed indices (8 B),
    # and publish gathered V0 into unbound v0ResGmBuffers (4096 B MTE3 write -> 4096 B MTE2_AIC read in qk).
    assert _ports(fetch_reads) == bank_ports | _named("query", "ori_block_table", "cmp_block_table") | {EMPTY_SLOT}
    assert tuple(access.logical_bytes for access in fetch_reads if access.operand_port in bank_ports) == (2048, 2048)
    assert tuple(access.logical_bytes for access in fetch_reads if not access.operand_port.present) == (8,)
    assert tuple((a.operand_port, a.copy_pipe, a.logical_bytes) for a in fetch_writes) == ((EMPTY_SLOT, "mte3", 4096),)
    qk = _accesses(program, "qk")
    assert tuple((a.direction, a.operand_port, a.logical_bytes) for a in qk) == (("read", EMPTY_SLOT, 4096),)
    _assert_directional_ports(op, program)


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_mla_prolog_binds_weights_norm_rope_and_cache_outputs(sku: str) -> None:
    spec = AttentionKernelSpec(
        variant="mla_prolog", num_q_heads=8, sequences=((1, 129),),
        prolog=Slot.of(MlaPrologParams(7168, 1536, 512, 128, 64, emit_query_norm_out=True)),
    )
    inputs = (
        "weight_uk", "rope_cos", "weight_uq_qr", "token_x", "weight_dkv_kr", "weight_dq",
        "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "slot_mapping",
    )
    op = _op(
        "mla_prolog", "ascend_mla_prolog_v3", symbols.MlaPrologV3WeightNz, spec,
        inputs=tuple(_port(name) for name in inputs),
        outputs=tuple(_port(name) for name in ("query_out", "query_rope_out", "query_norm_out", "kv_cache_out", "kr_cache_out")),
    )
    hw = resolve_hardware_env(sku)
    program = MLA_PROLOG_LEAF.kernel.build_program(op, hw)
    assert _ports(_accesses(program, "mm1_cq_mte2_aic")) == _named("token_x", "weight_dq")
    assert _ports(_accesses(program, "mm2_ckv_kr_mte2_aic")) == _named("token_x", "weight_dkv_kr")
    assert _ports(_accesses(program, "mm3_qc_qr_mte2_aic")) == _named("weight_uq_qr") | {EMPTY_SLOT}
    assert _ports(_accesses(program, "mm4_w_uk_mte2_aic")) == _named("weight_uk") | {EMPTY_SLOT}
    assert _ports(_accesses(program, "mm1_cq_fixpipe_gm")) == {EMPTY_SLOT}
    assert _ports(_accesses(program, "mm4_w_uk_fixpipe_gm")) == _named("query_out")
    assert _ports(_accesses(program, "cq_norm_mte2_aiv")) == _named("rmsnorm_gamma_cq") | {EMPTY_SLOT}
    assert _ports(_accesses(program, "query_rope_mte2_aiv")) == _named("rope_sin", "rope_cos") | {EMPTY_SLOT}
    assert _ports(_accesses(program, "kv_cache_mte3_gm")) == _named("kv_cache_out", "kr_cache_out")
    assert _ports(_accesses(program, "cq_norm_mte3_gm")) == _named("query_norm_out")
    assert _ports(_accesses(program, "query_rope_mte3_gm")) == _named("query_rope_out")
    assert program.total_work.total_aic_flops > 0
    _assert_directional_ports(op, program)
    geometry_only = MLA_PROLOG_LEAF.kernel.build_program(replace(op, input_ports=(), output_ports=()), hw)
    assert geometry_only.total_work.total_aic_flops == program.total_work.total_aic_flops
    assert not any(access.operand_port.present for stage, _ in geometry_only.stage_runs() for access in stage.hbm_accesses)


def test_sparse_indexer_equal_sized_outputs_and_workspace_keep_distinct_identities() -> None:
    spec = SparseIndexerKernelSpec(
        query_tokens=2, scanned_rows=128, request_spans=((2, 128),), index_heads=4, index_dim=64,
        topk_items=32, fused_topk=True, return_values=True,
    )
    op = _op(
        "sparse_indexer", "index_scores", "index_scores", spec,
        inputs=tuple(_port(name) for name in ("weights", "key", "query", "block_table")),
        outputs=(
            TensorPortContract("candidate_scores", "ND", DTypeCode.FP32, (2, 32), (2, 32), 256, 256),
            TensorPortContract("sparse_indices", "ND", DTypeCode.INT32, (2, 32), (2, 32), 256, 256),
        ),
    )
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, resolve_hardware_env(_A3))
    assert _ports(_accesses(program, "load_index_inputs")) == _named("query", "key", "weights", "block_table")
    assert _ports(_accesses(program, "materialize_scores")) == _ports(_accesses(program, "load_scores")) == {EMPTY_SLOT}
    outputs = _accesses(program, "store_index_output")
    assert tuple(access.operand_port for access in outputs) == (
        Slot.of(PortName("sparse_indices")), Slot.of(PortName("candidate_scores")),
    )
    assert tuple(access.logical_bytes for access in outputs) == (256, 256)
    assert program.total_work.total_aic_flops > 0
    _assert_directional_ports(op, program)


def test_cache_scatter_keeps_its_cold_copyin_charge_with_named_sources() -> None:
    spec = CacheCommitKernelSpec(variant="scatter_pa_kv_cache", state_plane="gqa_kv", tokens=1, row_bytes=512)
    op = _op(
        "sparse_indexer", symbols.ScatterPaKvCache, symbols.ScatterPaKvCache, spec,
        inputs=(_port("value"), _port("slot_mapping", 4), _port("key")), outputs=(_port("output", 512),),
    )
    hw = resolve_hardware_env(_A5)
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    reads = _accesses(program, "load_index_cache_source")
    assert _ports(reads) == _named("key", "value", "slot_mapping")
    assert _ports(_accesses(program, "store_index_cache")) == _named("output")
    # Arch35 DUAL_IN_OUT issues a cold CopyIn for (value, slot_mapping, key) = 516 B plus an L2-hit
    # second slot_mapping read (4 B) for the independent V queue, keeping cold HBM traffic at align_up(516).
    cold_reads = tuple(access for access in reads if access.l2_bypass)
    reused_slots = tuple(access for access in reads if not access.l2_bypass)
    assert _ports(cold_reads) == _named("key", "value", "slot_mapping")
    assert sum(access.logical_bytes for access in cold_reads) == 516
    assert tuple((a.operand_port, a.logical_bytes, a.hit_bytes, a.miss_bytes) for a in reused_slots) == (
        (Slot.of(PortName("slot_mapping")), 4, 4, 0),
    )
    assert sum(access.logical_bytes for access in reads) == 520
    assert program.total_work.hbm_read_bytes == align_up(516, hw.microarch.value.hbm_burst_granule_bytes)
    _assert_directional_ports(op, program)
