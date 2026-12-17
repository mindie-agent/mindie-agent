# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit tests for physical stage lowering in sparse_indexer and causal_conv leaves."""

from __future__ import annotations

from dataclasses import replace
from inspect import getsource
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.symbols import AbiLaunchPath
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CandidateMergeParams,
    CandidateMergeRoute,
    CausalConvParams,
    LeafKernelSpec,
    QuantIndexerV2Reduction,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.causal_conv import leaf as causal_conv_leaf_module
from mindie_agent.sim.prediction.operators.causal_conv.leaf import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sparse_indexer import leaf as sparse_indexer_leaf_module
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.schema.common import dtype_bytes

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_A5_PR = "Ascend950PR_9579"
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


def _stage_map(program: LeafExecutionProgram) -> dict[str, tuple[tuple[str, ...], int]]:
    return {
        stage.stage_id: (tuple(p.pipe for p in stage.placement), len(stage.caps))
        for stage, _ in program.stage_runs()
    }


def test_sparse_indexer_has_no_declared_stages_shortcut() -> None:
    assert "_declared_stages" not in vars(sparse_indexer_leaf_module)


def test_sparse_indexer_quant_v2_reduction_builds_physical_cube_and_aiv_stages() -> None:
    hw = resolve_hardware_env(_A3)
    reduction = QuantIndexerV2Reduction(
        head_reduction_tile=16, active_query_rows=1, weight_ops_per_head=17,
        topk_comparisons=288.0, sentinel_fills=480,
    )
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=1, query_tokens=1, scanned_rows=32,
        index_heads=64, index_dim=128, topk_items=512, fused_topk=True, causal=True, compress_ratio=4,
        request_spans=((1, 128),), query_dtype=DTypeCode.INT8, cache_dtype=DTypeCode.INT8,
        head_weight_dtype=DTypeCode.FP16, output_dtype=DTypeCode.INT32, return_values=True,
        quant_v2_reduction=Slot.of(reduction),
    )
    op = _op(
        "sparse_indexer", "VllmAscendQuantLightningIndexerV2", "aclnnVllmAscendQuantLightningIndexerV2", spec,
        inputs=(
            _port("q", (1, 64, 128), "int8"),
            _port("k", (32, 128), "int8"),
            _port("w", (1, 64), "fp16"),
            _port("q_descale", (1, 64), "fp16"),
            _port("k_descale", (32,), "fp16"),
        ),
        outputs=(_port("indices", (1, 1, 512), "int32"), _port("sparse_values", (1, 1, 512), "fp32")),
    )
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    assert tuple(stage.stage_id for stage in program.stages) == (
        "prepare_query_weights", "score_qk_and_reduce", "select_topk", "store_index_output",
    )
    assert program.lineage.core_type == "MIX"
    assert program.total_work.aic_flops == (("int8", 2 * 32 * 64 * 128), ("fp16", 2 * 32 * 64 * 16))
    assert program.useful_flops.value == (("int8", float(2 * 32 * 64 * 128)), ("fp16", float(2 * 32 * 64 * 16)))
    assert program.total_work.total_aiv_ops == 1920
    assert program.total_work.fixpipe_bytes == 32 * 64 * 2 + 32 * 4
    assert program.total_work.mte1_bytes == 8192 + 4096 + 2048 + 4096
    assert program.memory_delta.workspace_peak_bytes == 2048 + 128
    assert all(stage.placement for stage in program.stages)
    assert any(cap.pipe == "fixpipe" for cap in program.stages[1].caps)
    assert program.stages[2].latency_ms > 0
    bound_ports = {
        access.operand_port.value
        for stage in program.stages
        for access in stage.hbm_accesses
        if access.operand_port.present
    }
    assert bound_ports == {
        PortName("q"), PortName("k"), PortName("w"), PortName("q_descale"),
        PortName("k_descale"), PortName("indices"), PortName("sparse_values"),
    }


def test_sparse_indexer_vector_ssa_prep_lowers_via_vector_term_stages() -> None:
    hw = resolve_hardware_env(_A5)
    prep_shape = (4, 8, 64)
    req_shape = (4,)
    nonempty_sem = VectorSemantics(
        inputs=(
            (PortName("q"), _port("q", prep_shape, "bf16")),
            (PortName("req_ids"), _port("req_ids", req_shape, "int32")),
        ),
        terms=(
            VectorTermBinding("valid_mask", "compare", "ge", ("req_ids", 0), req_shape, DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL)),
            VectorTermBinding("q_out", "indexed_move", "gather", ("q", "req_ids"), prep_shape, DTypeCode.BF16),
        ),
        outputs=(
            (PortName("q_out"), _port("q_out", prep_shape, "bf16")),
            (PortName("valid_mask"), _port("valid_mask", req_shape, "bool")),
        ),
    )
    nonempty_op = _op(
        "sparse_indexer", "_prepare_nonempty_keypool_inputs_kernel", "_prepare_nonempty_keypool_inputs_kernel",
        VectorNormKernelSpec(variant="ssa", rows=4, width=512, vector_terms=Slot.of(nonempty_sem)),
        launch="triton",
    )
    nonempty_prog = SPARSE_INDEXER_LEAF.kernel.build_program(nonempty_op, hw)
    assert nonempty_prog.total_work.total_aiv_ops > 0
    assert nonempty_prog.total_work.mte2_aiv_bytes > 0
    assert nonempty_prog.total_work.mte3_bytes > 0
    assert nonempty_prog.memory_delta.ub_peak_bytes > 0
    assert all(stage.placement for stage in nonempty_prog.stages)

    pack_sem = VectorSemantics(
        inputs=(
            (PortName("indices"), _port("indices", (8, 64), "int32")),
            (PortName("row_map"), _port("row_map", (4,), "int32")),
        ),
        terms=(
            VectorTermBinding("packed", "indexed_move", "gather", ("indices", "row_map"), (4, 64), DTypeCode.INT32),
            VectorTermBinding("clamped", "compare", "ge", ("packed", 0), (4, 64), DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL)),
            VectorTermBinding("out_idx", "select", "where", ("clamped", "packed", -1), (4, 64), DTypeCode.INT32),
        ),
        outputs=((PortName("out_idx"), _port("out_idx", (4, 64), "int32")),),
    )
    pack_op = _op(
        "sparse_indexer", "_pack_indices_kernel", "_pack_indices_kernel",
        VectorNormKernelSpec(variant="ssa", rows=4, width=64, input_dtype=DTypeCode.INT32, output_dtype=DTypeCode.INT32,
                             vector_terms=Slot.of(pack_sem)),
        launch="triton",
    )
    pack_prog = SPARSE_INDEXER_LEAF.kernel.build_program(pack_op, hw)
    assert pack_prog.total_work.total_aiv_ops > 0
    assert pack_prog.total_work.mte2_aiv_bytes > 0
    assert pack_prog.total_work.mte3_bytes > 0
    assert all(stage.placement for stage in pack_prog.stages)


@pytest.mark.parametrize("route", ("owner_prefix", "presorted_merge", "full_sort"))
def test_sparse_indexer_candidate_merge_emits_physical_stages(route: CandidateMergeRoute) -> None:
    hw = resolve_hardware_env(_A5)
    merge = CandidateMergeParams(tile_rows=4, top_k=2048, peers=2, route=route, sort_casts=False)
    impl = "_merge_owner_prefix" if route == "owner_prefix" else "_merge_candidates"
    spec = VectorNormKernelSpec(
        variant="topk_sort", rows=4, width=2048, input_dtype=DTypeCode.INT32, output_dtype=DTypeCode.INT32,
        candidate_merge=Slot.of(merge),
    )
    op = _op(
        "sparse_indexer", impl, impl, spec, launch="triton",
        inputs=(_port("gathered", (2, 4, 2048, 2), "int32"),),
        outputs=(_port("indices", (4, 2048), "int32"),),
    )
    program = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    assert tuple(stage.stage_id for stage in program.stages) == (
        "load_candidates", "merge_candidates", "store_merged_indices",
    )
    read_bytes, write_bytes, merge_ops = merge.work()
    assert program.total_work.total_aiv_ops == pytest.approx(merge_ops)
    assert program.total_work.mte2_aiv_bytes == read_bytes
    assert program.total_work.mte3_bytes == write_bytes
    assert all(stage.placement for stage in program.stages)
    if route == "full_sort":
        assert program.memory_delta.workspace_peak_bytes == 4 * 2048 * 8 * 2
        assert program.stages[1].latency_ms > 0


def test_sparse_indexer_sharded_pack_and_cache_writers_emit_physical_stages() -> None:
    hw = resolve_hardware_env(_A5)
    for impl, stage_name in (
        ("_prepare_local_sort_inputs", "prepare_local_sort_inputs"),
        ("_pack_candidates", "pack_candidates"),
        ("_pack_sorted_candidates", "sort_local_candidates"),
    ):
        bf16_op = _op(
            "sparse_indexer", impl, impl,
            VectorNormKernelSpec(variant="pointwise_alu", rows=4, width=2048,
                                 input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.INT32),
            launch="triton",
            inputs=(_port("indices", (4, 2048), "int32"), _port("candidate_scores", (4, 2048), "bf16")),
            outputs=(_port("packed", (4, 2048, 2), "int32"),),
        )
        prog = SPARSE_INDEXER_LEAF.kernel.build_program(bf16_op, hw)
        assert any(stage.stage_id == stage_name for stage in prog.stages)
        assert prog.total_work.total_aiv_ops > 0
        assert prog.total_work.hbm_read_bytes == 4 * 2048 * (4 + 2)
        assert prog.total_work.hbm_write_bytes == 4 * 2048 * 8
        assert all(stage.placement and stage.caps for stage in prog.stages)
        if impl == "_pack_sorted_candidates":
            fp32_op = replace(
                bf16_op,
                input_ports=(_port("indices", (4, 2048), "int32"), _port("candidate_scores", (4, 2048), "fp32")),
            )
            fp32_prog = SPARSE_INDEXER_LEAF.kernel.build_program(fp32_op, hw)
            assert fp32_prog.total_work.total_aiv_ops > prog.total_work.total_aiv_ops

    writers: tuple[tuple[str, Literal["mxfp4_quantize", "region_summary"]], ...] = (
        ("_write_mxfp4_indexer_cache_kernel", "mxfp4_quantize"),
        ("_update_decode", "region_summary"),
        ("_update_prefill", "region_summary"),
        ("_update_verify", "region_summary"),
    )
    for impl, kind in writers:
        spec = CacheCommitKernelSpec(
            variant="index_cache_writer", state_plane="index_k", tokens=4, slot_count=4, row_bytes=64,
            source_dtype=DTypeCode.BF16,
            cache_dtype=DTypeCode.MXFP4 if kind == "mxfp4_quantize" else DTypeCode.FP8_E4M3,
            scale_bytes_per_token=4, index_write_kind=kind, index_input_rows=4, index_payload_width=128,
        )
        op = _op(
            "sparse_indexer", impl, impl, spec, launch="triton",
            inputs=(_port("key", (4, 128), "bf16"),),
            outputs=(_port("index_cache", (4, 64), "uint8"),),
        )
        prog = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
        assert tuple(stage.stage_id for stage in prog.stages) == (
            "load_index_cache_source", "compute_index_cache", "store_index_cache",
        )
        assert prog.total_work.total_aiv_ops == spec.index_write_work()
        assert all(stage.placement and stage.caps for stage in prog.stages)

    bad_op = _op(
        "sparse_indexer", symbols.LightningIndexer, symbols.LightningIndexer,
        VectorNormKernelSpec(variant="pointwise_alu", rows=4, width=64),
    )
    with pytest.raises(ValueError, match="sparse_indexer_unsupported_binding"):
        SPARSE_INDEXER_LEAF.kernel.build_program(bad_op, hw)


def test_causal_conv_vector_spec_lowers_to_physical_rolling_waves() -> None:
    hw = resolve_hardware_env(_A5)
    source = getsource(causal_conv_leaf_module)
    assert "elementwise_generic" not in source
    assert "declared_work" not in source

    channels, width, tokens = 192, 4, 8
    fn_inputs = (_port("x", (tokens, channels), "bf16"), _port("weight", (width, channels), "bf16"))
    fn_outputs = (_port("y", (tokens, channels), "bf16"),)
    vec_fn = _op(
        "causal_conv", symbols.CausalConv1dFn, symbols.CausalConv1dFn,
        VectorNormKernelSpec(variant="pointwise_activation", rows=tokens, width=channels,
                             input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16, is_sfu=True),
        inputs=fn_inputs, outputs=fn_outputs,
    )
    rec_fn = _op(
        "causal_conv", symbols.CausalConv1dFn, symbols.CausalConv1dFn,
        RecurrentKernelSpec(
            variant="causal_conv_prefill", lengths=(tokens,), dtype=DTypeCode.BF16, state_dtype=DTypeCode.BF16,
            has_initial_state=(False,),
            causal_conv=Slot.of(CausalConvParams(
                channels=channels, kernel_width=width, mode="varlen", has_bias=False, activation="silu",
                write_state=False, state_history_slots=width - 1, seq_lengths=(tokens,),
            )),
        ),
        inputs=fn_inputs, outputs=fn_outputs,
    )
    vec_prog = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(vec_fn, hw)
    rec_prog = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(rec_fn, hw)
    assert vec_prog.execution_kind == "periodic_waves"
    assert vec_prog.use_c11_wave_accel is True
    assert vec_prog.total_work == rec_prog.total_work
    assert _stage_map(vec_prog) == _stage_map(rec_prog)

    assert isinstance(vec_fn.spec, VectorNormKernelSpec)
    no_act = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(
        replace(vec_fn, spec=replace(vec_fn.spec, is_sfu=False)), hw,
    )
    assert vec_prog.total_work.total_aiv_ops > no_act.total_work.total_aiv_ops

    upd_inputs = (
        _port("x", (2, channels), "bf16"),
        _port("weight", (width, channels), "bf16"),
        _port("bias", (channels,), "bf16"),
        _port("conv_states", (2, width - 1, channels), "bf16"),
    )
    upd_outputs = (
        _port("y", (2, channels), "bf16"),
        _port("conv_state", (2, width - 1, channels), "bf16"),
    )
    vec_upd = _op(
        "causal_conv", symbols.CausalConv1d, symbols.CausalConv1d,
        VectorNormKernelSpec(rows=2, width=channels, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
        inputs=upd_inputs, outputs=upd_outputs,
        attrs=LogicalOpAttributes(sequence_count=Slot.of(2), activation_kind=Slot.of("silu")),
    )
    upd_prog = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(vec_upd, hw)
    upd_stages = {stage.stage_id for stage, _ in upd_prog.stage_runs()}
    assert "update_issue" not in upd_stages
    assert {"read_sequence_metadata", "weights_and_history", "input", "convolution",
            "output", "state_writeback"} <= upd_stages
    assert upd_prog.total_work.total_aiv_ops > 0
    assert upd_prog.total_work.hbm_write_bytes > 0
    upd_ports = {
        access.operand_port.value
        for stage, _ in upd_prog.stage_runs()
        for access in stage.hbm_accesses
        if access.operand_port.present
    }
    assert upd_ports == {
        PortName("x"), PortName("weight"), PortName("bias"),
        PortName("conv_states"), PortName("y"), PortName("conv_state"),
    }

    missing_width = _op(
        "causal_conv", symbols.CausalConv1dFn, symbols.CausalConv1dFn,
        VectorNormKernelSpec(rows=4, width=channels, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
        inputs=(_port("x", (4, channels), "bf16"),),
        outputs=(_port("y", (4, channels), "bf16"),),
    )
    with pytest.raises(ValueError, match="causal_conv_requires_kernel_width"):
        CAUSAL_CONV_DESCRIPTOR.kernel.build_program(missing_width, hw)


def test_sparse_indexer_a5_pr_falls_back_to_certified_upper_capacity() -> None:
    hw = resolve_hardware_env(_A5_PR)
    quant_op = _op(
        "sparse_indexer", "VllmAscendQuantLightningIndexerV2", "aclnnVllmAscendQuantLightningIndexerV2",
        SparseIndexerKernelSpec(
            variant="lightning_indexer_fused_topk", batch_size=1, query_tokens=1, scanned_rows=32,
            index_heads=64, index_dim=128, topk_items=512, fused_topk=True, causal=True, compress_ratio=4,
            request_spans=((1, 128),), query_dtype=DTypeCode.INT8, cache_dtype=DTypeCode.INT8,
            head_weight_dtype=DTypeCode.FP16, output_dtype=DTypeCode.INT32, return_values=True,
            quant_v2_vector_reduction=True,
        ),
        inputs=(
            _port("q", (1, 64, 128), "int8"), _port("k", (32, 128), "int8"),
            _port("w", (1, 64), "fp16"), _port("query_scale", (1, 64), "fp16"), _port("key_scale", (32,), "fp16"),
        ),
        outputs=(_port("indices", (1, 1, 512), "int32"), _port("sparse_values", (1, 1, 512), "fp32")),
    )
    quant_prog = SPARSE_INDEXER_LEAF.kernel.build_program(quant_op, hw)
    assert all(stage.caps for stage in quant_prog.stages)
    # Arch35 emits a 16-bit score key in Vec1. The second FP16 Cube
    # reduction belongs to the Arch22 template only.
    score, store = quant_prog.stages
    # Dual-destination QLIV2 issues two G rows for a single S1 row.
    assert score.work.aic_flops == ((DTypeCode.INT8, 2 * 32 * (2 * 64) * 128),)
    assert quant_prog.useful_flops.value == ((DTypeCode.INT8, 2 * 32 * 64 * 128),)
    assert any(cap.pipe == "fixpipe" and cap.max_rate > 0 for cap in score.caps)
    assert score.latency_ms > 0 and store.stage_id == "store_index_output"
    assert sum(a.logical_bytes for a in store.hbm_accesses) == 512 * (4 + 4)

    merge = CandidateMergeParams(tile_rows=4, top_k=2048, peers=2, route="full_sort", sort_casts=False)
    merge_op = _op(
        "sparse_indexer", "_merge_candidates", "_merge_candidates",
        VectorNormKernelSpec(variant="topk_sort", rows=4, width=2048,
                             input_dtype=DTypeCode.INT32, output_dtype=DTypeCode.INT32,
                             candidate_merge=Slot.of(merge)),
        launch="triton",
        inputs=(_port("gathered", (2, 4, 2048, 2), "int32"),),
        outputs=(_port("indices", (4, 2048), "int32"),),
    )
    merge_prog = SPARSE_INDEXER_LEAF.kernel.build_program(merge_op, hw)
    assert all(stage.caps for stage in merge_prog.stages)
    assert merge_prog.stages[1].latency_ms > 0

    pack_op = _op(
        "sparse_indexer", "_pack_sorted_candidates", "_pack_sorted_candidates",
        VectorNormKernelSpec(variant="pointwise_alu", rows=4, width=2048,
                             input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.INT32),
        launch="triton",
        inputs=(_port("indices", (4, 2048), "int32"), _port("candidate_scores", (4, 2048), "bf16")),
        outputs=(_port("packed", (4, 2048, 2), "int32"),),
    )
    pack_prog = SPARSE_INDEXER_LEAF.kernel.build_program(pack_op, hw)
    assert all(stage.caps for stage in pack_prog.stages)
    sort_stage = next(stage for stage in pack_prog.stages if stage.stage_id == "sort_local_candidates")
    assert sort_stage.latency_ms > 0


def test_sparse_indexer_qsa_pack_does_not_double_count_bound_output_port() -> None:
    hw = resolve_hardware_env(_A5)
    op = _op(
        "sparse_indexer", "_pack_indices_kernel", "_pack_qsa_group_indices_kernel",
        VectorNormKernelSpec(variant="pointwise_alu", rows=2, width=515,
                             input_dtype=DTypeCode.INT32, output_dtype=DTypeCode.INT32),
        launch="triton",
        inputs=(_port("output", (2, 512), "int32"),),
        outputs=(_port("group_indices", (2, 515), "int32"),),
    )
    prog = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    assert prog.total_work.hbm_read_bytes == 4096
    assert prog.total_work.hbm_write_bytes == 2 * 515 * 4


def test_causal_conv_inplace_state_writeback_and_decode_batch_inference() -> None:
    hw = resolve_hardware_env(_A5)
    channels, width, batch = 192, 4, 2
    op = _op(
        "causal_conv", symbols.CausalConv1d, symbols.CausalConv1d,
        VectorNormKernelSpec(rows=batch, width=channels, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16),
        inputs=(
            _port("x", (batch, channels), "bf16"),
            _port("weight", (width, channels), "bf16"),
            _port("conv_states", (batch, width - 1, channels), "bf16"),
        ),
        outputs=(_port("y", (batch, channels), "bf16"),),
    )
    prog = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(op, hw)
    stages = {stage.stage_id: stage for stage, _ in prog.stage_runs()}
    assert "state_writeback" in stages
    writeback = stages["state_writeback"]
    expected_state_bytes = batch * (width - 1) * channels * 2
    assert sum(access.logical_bytes for access in writeback.hbm_accesses) == expected_state_bytes
    assert all(access.operand_port == Slot.of(PortName("conv_states")) for access in writeback.hbm_accesses)
    # Without explicit sequence_count, decode batch is inferred from 3D conv_states[0] (2 seqs of len 1).
    rolling_phases = [
        phase for wave in prog.tile_waves for phase in wave.phases if phase.phase_id == "rolling_window"
    ]
    assert len(rolling_phases) == 1
    assert rolling_phases[0].repeat_count == 1
