# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 2B whitebox physics tests for SparseIndexer, Compressor, and SharedKV."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import StorageFormat, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, StageRole
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CompressionPoolParams,
    LeafKernelSpec,
    SharedKvParams,
    SparseIndexerKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_enums import AccessDirection, TransferPipe
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.sharedkv import SHAREDKV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sharedkv.leaf import (
    SCFA_IMPLEMENTATION,
    SHAREDKV_CFA_RATIO,
    SHAREDKV_HEADS,
    SHAREDKV_METADATA_WORDS,
    SHAREDKV_PAGE_ROWS,
    SHAREDKV_SCFA_RATIO,
    SHAREDKV_TOPK,
    SHAREDKV_WIDTH,
    SHAREDKV_WINDOW,
)
from mindie_agent.sim.prediction.operators.sparse_indexer import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.sparse_indexer.index_traffic import _running_sort_passes
from mindie_agent.sim.prediction.operators.sparse_indexer.lightning import (
    ARCH35_V1_RADIX_PASSES,
    DSL_RADIX_PASSES,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import (
    ModelingError,
    UnmodeledCapabilityError,
    align_up,
    dtype_bytes,
)

pytestmark = pytest.mark.tier0

_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_9582 = "Ascend950DT_9582"
_A5_9579 = "Ascend950PR_9579"


def _port(
    name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16, layout: StorageFormat = "ND",
) -> TensorPortContract:
    code = parse_dtype_code(dtype)
    size = ceil(prod(shape) * dtype_bytes(code))
    return TensorPortContract(name, layout, code, shape, shape, size, size)


def _layout(port: TensorPortContract) -> PhysicalTensorLayout:
    return PhysicalTensorLayout(
        port.port_name, port.logical_shape, port.physical_shape, port.storage_format,
        port.dtype, port.payload_bytes, port.physical_bytes,
    )


def _op(
    family: Literal["sparse_indexer", "sharedkv"], impl: str, symbol: str, spec: LeafKernelSpec, *,
    inputs: tuple[TensorPortContract, ...] = (), outputs: tuple[TensorPortContract, ...] = (),
    launch_path: symbols.AbiLaunchPath = "aclnn",
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, launch_path, "caller", EMPTY_SLOT, abi_id=symbol)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, abi,
        tuple(_layout(p) for p in inputs), tuple(_layout(p) for p in outputs),
        spec, 0, EMPTY_SLOT, 0, "eager", (), (), input_ports=inputs, output_ports=outputs,
    )


def _replay_ms(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, program: LeafExecutionProgram) -> float:
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw).start(engine, op.occurrence_key[-1], engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    return done.time


def _qli_v2_op(
    rows: int, *, layout_key: StorageFormat = "PA_BBND", dtype: DTypeCode = DTypeCode.INT8,
    request_spans: tuple[tuple[int, int], ...] | None = None,
) -> PhysicalKernelOp:
    spans = request_spans if request_spans is not None else ((1, rows),)
    batch = len(spans)
    query_tokens = sum(q for q, _ in spans)
    max_rows = max(ctx for _, ctx in spans)
    weights = DTypeCode.FP16 if dtype == DTypeCode.INT8 else DTypeCode.FP32
    impl = (
        symbols.QuantLightningIndexerV2 if dtype == DTypeCode.INT8
        else symbols.LightningIndexerV2
    )
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=batch, query_tokens=query_tokens,
        scanned_rows=max_rows, index_heads=64, index_dim=128, topk_items=512,
        fused_topk=True, request_spans=spans, query_dtype=dtype, cache_dtype=dtype,
        head_weight_dtype=weights, layout_key=layout_key, return_values=False,
    )
    inputs: tuple[TensorPortContract, ...] = (
        _port("q", (query_tokens, 64, 128), dtype),
        _port("k", (max_rows, 128), dtype, layout_key),
        _port("w", (query_tokens, 64), weights),
    )
    if layout_key.startswith("PA_"):
        inputs += (_port("block_table", (batch, (max_rows + 127) // 128), "int32"),)
    if dtype == DTypeCode.INT8:
        inputs += (_port("q_descale", (query_tokens, 64), weights), _port("k_descale", (max_rows,), weights))
    return _op(
        "sparse_indexer", impl, impl, spec, inputs=inputs,
        outputs=(_port("indices", (query_tokens, 1, 512), "int32"),),
    )


def test_a5_v2_pa_bbnd_gather_cap_radix_passes_sync_and_setup() -> None:
    hw = resolve_hardware_env(_A5_9582)
    arch = hw.microarch.value
    paged_op = _qli_v2_op(16384, layout_key="PA_BBND", dtype=DTypeCode.INT8)
    dense_op = _qli_v2_op(16384, layout_key="TND", dtype=DTypeCode.INT8)
    bf16_op = _qli_v2_op(16384, layout_key="PA_BBND", dtype=DTypeCode.BF16)

    paged_prog = SPARSE_INDEXER_LEAF.kernel.build_program(paged_op, hw)
    dense_prog = SPARSE_INDEXER_LEAF.kernel.build_program(dense_op, hw)
    bf16_prog = SPARSE_INDEXER_LEAF.kernel.build_program(bf16_op, hw)

    paged_score = paged_prog.stages[0]
    dense_score = dense_prog.stages[0]
    bf16_score = bf16_prog.stages[0]

    # PA_BBND attaches gather_cold_bw(128B) cap strictly below cold_aic_hbm_bw(32).
    paged_hbm_caps = [c.max_rate for c in paged_score.caps if c.pipe == "hbm_r"]
    dense_hbm_caps = [c.max_rate for c in dense_score.caps if c.pipe == "hbm_r"]
    gather_bw_ms = hw.gather_cold_bw(128).value / 1000.0
    assert min(paged_hbm_caps) == pytest.approx(gather_bw_ms)
    assert min(paged_hbm_caps) < min(dense_hbm_caps)

    # Quantized V2 uses DSL_RADIX_PASSES (2) while BF16 V2 uses ARCH35_V1_RADIX_PASSES (4),
    # plus P03 fixpipe setup and P13/P12 sync overhead.
    sort_rate = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv").value
    fix_setup_ms = hw.primitive_band("P03_fixpipe", "setup_ns").value / 1e6
    mode4_ms = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns").value / 1e6
    paired_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value / 1e6
    flag_ms = (
        hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value
        + hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value
    ) / 1e6
    # 16384 rows across 32 AICs = 512 rows (4 panels of 128) on the busiest lane.
    expected_quant_ms = (512 * DSL_RADIX_PASSES * 1000.0 / sort_rate) + 4 * (fix_setup_ms + mode4_ms + flag_ms) + paired_ms
    expected_bf16_ms = (512 * ARCH35_V1_RADIX_PASSES * 1000.0 / sort_rate) + 4 * (fix_setup_ms + mode4_ms + flag_ms) + paired_ms
    # All four panels have the same shape. Replay the load -> L0 -> MMAD
    # -> Fixpipe -> Vec1 dependencies before the final per-row selection.
    def score_pipeline(stage: LeafStageSpec, score_ops: int) -> float:
        rates = dict(hw.rate_overlay.value.rates)
        dtype, flops = stage.work.aic_flops[0]
        reads = sum(a.dram_service_bytes for a in stage.hbm_accesses if a.direction == AccessDirection.READ.value)
        service = (
            reads / min(c.max_rate for c in stage.caps if c.pipe == TransferPipe.HBM_R.value),
            stage.work.mte1_bytes * 1000 / rates["mte1"],
            flops / (hw.native_cube_peak_tflops(dtype) * 1e9),
            stage.work.fixpipe_bytes * 1000 / rates["fixpipe"],
            score_ops * 2 * 1000 / rates["vector"],  # one live subcore per AIC
        )
        idle = [0.0] * len(service)
        for _ in range(4):
            ready = 0.0
            for idx, ms in enumerate(service):
                ready = idle[idx] = max(ready, idle[idx]) + ms / 4
        return idle[-1]

    assert paged_score.latency_ms == pytest.approx(expected_quant_ms + score_pipeline(paged_score, 16384 * 4 * 64))
    assert bf16_score.latency_ms == pytest.approx(expected_bf16_ms + score_pipeline(bf16_score, 16384 * (3 * 64 - 1)))
    assert bf16_score.latency_ms > paged_score.latency_ms

    # Skewed request spans must price the critical lane rather than uniform mean.
    skewed_op = _qli_v2_op(
        8192, layout_key="PA_BBND", dtype=DTypeCode.INT8,
        request_spans=((1, 128), (1, 128), (1, 128), (1, 8192)),
    )
    skewed_prog = SPARSE_INDEXER_LEAF.kernel.build_program(skewed_op, hw)
    mean_only_ms = (128 * 3 + 8192) * DSL_RADIX_PASSES * 1000.0 / (sort_rate * arch.aiv_count)
    assert skewed_prog.stages[0].latency_ms > mean_only_ms

    # Replay cleanly and confirm paged gather slows down a cold scan when L2 is small.
    cold_hw = replace(hw, microarch=Slot.of(replace(arch, l2_bytes=1024)))
    paged_cold = SPARSE_INDEXER_LEAF.kernel.build_program(paged_op, cold_hw)
    dense_cold = SPARSE_INDEXER_LEAF.kernel.build_program(dense_op, cold_hw)
    assert all(a.hit_bytes == 0 for a in paged_cold.stages[0].hbm_accesses)
    assert _replay_ms(paged_op, cold_hw, paged_cold) > _replay_ms(dense_op, cold_hw, dense_cold)


def test_a3_qli_v2_sync_all_paired_sync_and_p10_sort32_latency() -> None:
    hw = resolve_hardware_env(_A3_9382)
    arch = hw.microarch.value
    # Unsplit (1024 <= 2048 panel): 4 stages with V0->C1, C1->V1, Sort32 P10, and ProcessDecode SyncAll.
    unsplit_op = _qli_v2_op(1024, layout_key="PA_BBND", dtype=DTypeCode.INT8)
    unsplit_prog = SPARSE_INDEXER_LEAF.kernel.build_program(unsplit_op, hw)
    assert tuple(s.stage_id for s in unsplit_prog.stages) == (
        "prepare_query_weights", "score_qk_and_reduce", "select_topk", "store_index_output",
    )
    prep, score, select, store = unsplit_prog.stages
    paired_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value / 1e6
    sync_all_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / 1e6
    fix_setup_ms = hw.primitive_band("P03_fixpipe", "setup_ns").value / 1e6
    sort_rate = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv").value

    assert prep.latency_ms == pytest.approx(paired_ms)
    assert score.latency_ms == pytest.approx(fix_setup_ms + paired_ms)
    expected_passes = _running_sort_passes(1024, 2048, 512)
    assert expected_passes > 1024
    assert select.latency_ms == pytest.approx(expected_passes * 1000.0 / sort_rate)
    assert store.latency_ms == pytest.approx(sync_all_ms)
    # Paged gather cap applies on A3 PA_BBND as well (scaled to 1 active AIC).
    expected_gather_cap = hw.gather_cold_bw(128).value * 1 / (arch.aic_count * 1000.0)
    assert min(c.max_rate for c in score.caps if c.pipe == "hbm_r") == pytest.approx(expected_gather_cap)
    assert _replay_ms(unsplit_op, hw, unsplit_prog) > 0

    # Split (> 5 panels of 2048 = 10240): _ld_work emits scores_ready SyncAll, store does not double-charge it.
    split_op = _qli_v2_op(16384, layout_key="PA_BBND", dtype=DTypeCode.INT8)
    split_prog = SPARSE_INDEXER_LEAF.kernel.build_program(split_op, hw)
    stages_by_id = {s.stage_id: s for s in split_prog.stages}
    assert stages_by_id["scores_ready"].stage_role == StageRole.SYNC
    assert stages_by_id["scores_ready"].latency_ms == pytest.approx(sync_all_ms)
    assert stages_by_id["store_index_output"].latency_ms == 0.0
    assert _replay_ms(split_op, hw, split_prog) > _replay_ms(unsplit_op, hw, unsplit_prog)


@pytest.mark.parametrize("sku", (_A3_9362, _A5_9582))
def test_fused_compressor_cube_flops_splitk_fp32_workspace_and_barriers(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    tokens, hidden, head_dim, coff, ratio = 4, 4096, 512, 1, 4
    spec = SparseIndexerKernelSpec(
        variant="dsa_indexer_prolog", batch_size=tokens, query_tokens=tokens,
        scanned_rows=hidden, index_heads=coff, index_dim=head_dim,
        compress_ratio=ratio, query_dtype=DTypeCode.BF16, cache_dtype=DTypeCode.BF16,
        output_dtype=DTypeCode.BF16,
    )
    op = _op(
        "sparse_indexer", symbols.Compressor, symbols.Compressor, spec,
        inputs=(
            _port("x", (tokens, hidden), "bf16"),
            _port("w_kv", (coff * head_dim, hidden), "bf16"),
            _port("w_gate", (coff * head_dim, hidden), "bf16"),
            _port("ape", (ratio, coff * head_dim), "fp32"),
            _port("norm_weight", (head_dim,), "bf16"),
        ),
        outputs=(_port("cmp_kv", (1, head_dim), "bf16"),),
    )
    prog = SPARSE_INDEXER_LEAF.kernel.build_program(op, hw)
    stage_ids = tuple(s.stage_id for s in prog.stages)
    assert stage_ids == (
        "compressor_cube_proj", "compressor_cv_sync", "compressor_ring_pool",
        "compressor_vec_sync", "compressor_norm_rope",
    )
    # 4 * T * H * coff * D useful FLOPs conservation.
    assert prog.useful_flops.value == (("bf16", float(4 * tokens * hidden * coff * head_dim)),)
    assert prog.total_work.total_aic_flops >= 4 * tokens * hidden * coff * head_dim
    assert prog.total_work.total_aiv_ops > 0
    assert prog.total_work.hbm_read_bytes > 0
    assert prog.total_work.hbm_write_bytes > 0
    # Split-K fills AICs and writes FP32 GM workspace on BOTH A3 and A5.
    cube_stage = prog.stages[0]
    aic_units = next(p.units for p in cube_stage.placement if p.pipe == "aic")
    assert len(aic_units) >= arch.aic_count // 2
    assert prog.memory_delta.workspace_peak_bytes > 0
    assert cube_stage.work.fixpipe_bytes > 2 * tokens * coff * head_dim * 4
    # Cross-core mode0+mode2 sync and Vec SyncAll are non-zero.
    assert prog.stages[1].latency_ms > 0
    assert prog.stages[3].latency_ms > 0
    assert _replay_ms(op, hw, prog) > 0


def test_quant_compressor_a5_only_and_decoupled_compressor_nonzero_work() -> None:
    a5_hw = resolve_hardware_env(_A5_9582)
    a3_hw = resolve_hardware_env(_A3_9362)
    tokens, hidden, head_dim, coff, ratio = 8, 4096, 512, 1, 4
    q_spec = SparseIndexerKernelSpec(
        variant="dsa_indexer_prolog", batch_size=tokens, query_tokens=tokens,
        scanned_rows=hidden, index_heads=coff, index_dim=head_dim,
        compress_ratio=ratio, query_dtype=DTypeCode.HIFLOAT8, cache_dtype=DTypeCode.HIFLOAT8,
        output_dtype=DTypeCode.BF16,
    )
    q_op = _op(
        "sparse_indexer", "aclnnQuantCompressor", "aclnnQuantCompressor", q_spec,
        inputs=(
            _port("x", (tokens, hidden), "hifloat8"),
            _port("w_kv", (coff * head_dim, hidden), "hifloat8"),
            _port("w_gate", (coff * head_dim, hidden), "hifloat8"),
            _port("x_descale", (tokens,), "fp32"),
            _port("wkv_descale", (coff * head_dim,), "fp32"),
            _port("wgate_descale", (coff * head_dim,), "fp32"),
        ),
        outputs=(_port("cmp_kv", (2, head_dim), "bf16"),),
    )
    q_prog = SPARSE_INDEXER_LEAF.kernel.build_program(q_op, a5_hw)
    assert tuple(s.stage_id for s in q_prog.stages) == (
        "compressor_cube_proj", "compressor_cv_sync", "compressor_ring_pool",
    )
    assert q_prog.useful_flops.value == (("hifloat8", float(4 * tokens * hidden * coff * head_dim)),)
    assert q_prog.memory_delta.workspace_peak_bytes > 0
    assert _replay_ms(q_op, a5_hw, q_prog) > 0
    with pytest.raises(UnmodeledCapabilityError, match="QuantCompressor"):
        SPARSE_INDEXER_LEAF.kernel.build_program(q_op, a3_hw)

    # Decoupled VectorNormKernelSpec Compressor must NEVER collapse to 0-work launch-only.
    pool_spec = VectorNormKernelSpec(
        variant="compression_pool", rows=4, width=512,
        compression_pool=Slot.of(CompressionPoolParams(completed_rows=1, ratio=4, width=512, expansion=2)),
    )
    pool_op = _op(
        "sparse_indexer", symbols.Compressor, symbols.Compressor, pool_spec,
        inputs=(_port("values", (4, 1024), "bf16"), _port("gates", (4, 1024), "bf16")),
        outputs=(_port("output", (1, 512), "bf16"),),
    )
    pool_prog = SPARSE_INDEXER_LEAF.kernel.build_program(pool_op, a3_hw)
    assert pool_prog.total_work.total_aiv_ops > 0
    assert pool_prog.total_work.hbm_read_bytes > 0
    assert pool_prog.total_work.hbm_write_bytes > 0
    assert _replay_ms(pool_op, a3_hw, pool_prog) > 0


def _sharedkv_prefill_op(*, head_dim: int = 512, cmp_ratio: float = 4.0, suffix: int = 32) -> PhysicalKernelOp:
    spec = AttentionKernelSpec(
        variant="sharedkv", phase="prefill", query_tokens=2, sequences=((2, 128),),
        num_q_heads=4, num_kv_heads=1, head_dim=head_dim, v_head_dim=head_dim,
        window_size=64, kv_layout="ND",
        sharedkv=Slot.of(SharedKvParams(64, suffix, 1, cmp_ratio=cmp_ratio)),
    )
    return _op(
        "sharedkv", SCFA_IMPLEMENTATION, "SparseAttnSharedkv", spec,
        inputs=(
            _port("q", (2, 4, head_dim), "bf16"),
            _port("ori_kv", (64, head_dim), "bf16"),
            _port("cmp_kv", (suffix, head_dim), "bf16"),
            _port("cmp_sparse_indices", (suffix,), "int32"),
            _port("sinks", (4,), "fp32"),
        ),
        outputs=(_port("out", (2, 4, head_dim), "bf16"),),
        launch_path="vllm_ascend_csrc",
    )


def _sharedkv_native_decode_op(*, batch: int = 2, context: int = 529, ratio: int = SHAREDKV_SCFA_RATIO) -> PhysicalKernelOp:
    ori_pages = ceil(context / SHAREDKV_PAGE_ROWS)
    inputs: list[TensorPortContract] = [
        _port("q", (batch, SHAREDKV_HEADS, SHAREDKV_WIDTH), "bf16"),
        _port("ori_kv", (batch * ori_pages, SHAREDKV_PAGE_ROWS, 1, SHAREDKV_WIDTH), "bf16"),
        _port("ori_block_table", (batch, ori_pages), "int32"),
        _port("sinks", (SHAREDKV_HEADS,), "fp32"),
        _port("metadata", (SHAREDKV_METADATA_WORDS,), "int32"),
        _port("cu_seqlens_q", (batch + 1,), "int32"),
        _port("seqused_kv", (batch,), "int32"),
    ]
    if ratio > 1:
        cmp_pages = ceil((context // ratio) / SHAREDKV_PAGE_ROWS)
        inputs.append(_port("cmp_kv", (batch * cmp_pages, SHAREDKV_PAGE_ROWS, 1, SHAREDKV_WIDTH), "bf16"))
        inputs.append(_port("cmp_block_table", (batch, cmp_pages), "int32"))
    if ratio == SHAREDKV_SCFA_RATIO:
        inputs.append(_port("cmp_sparse_indices", (batch, 1, SHAREDKV_TOPK), "int32"))
    suffix = 0 if ratio == 1 else (SHAREDKV_TOPK if ratio == SHAREDKV_SCFA_RATIO else context // ratio)
    spec = AttentionKernelSpec(
        variant="sharedkv", phase="decode", batch_size=batch, query_tokens=batch,
        num_q_heads=SHAREDKV_HEADS, num_kv_heads=1, head_dim=SHAREDKV_WIDTH, v_head_dim=SHAREDKV_WIDTH,
        sequences=((1, context),) * batch, window_size=SHAREDKV_WINDOW, kv_layout="ND",
        sharedkv=Slot.of(SharedKvParams(
            prefix_tokens=SHAREDKV_WINDOW, suffix_tokens=suffix,
            shared_batch_size=batch, prefix_reuse_applied=False,
            scratch_policy="resident", cmp_ratio=ratio,
        )),
    )
    return _op(
        "sharedkv", SCFA_IMPLEMENTATION, symbols.SparseAttnSharedkv, spec,
        inputs=tuple(inputs),
        outputs=(_port("out", (batch, SHAREDKV_HEADS, SHAREDKV_WIDTH), "bf16"), _port("softmax_lse", (0,), "fp32")),
        launch_path="ascend_custom_ops",
    )


@pytest.mark.parametrize("sku", (_A3_9362, _A3_9382, _A5_9582, _A5_9579))
def test_sharedkv_all_stages_carry_pipecapterms_and_a5_runs_legally(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    op = _sharedkv_native_decode_op(batch=2, context=529, ratio=SHAREDKV_SCFA_RATIO)
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)

    all_stages = [stage for stage, _ in program.stage_runs()]
    assert len(all_stages) >= 14
    # Every stage (all 14 wave stages + read_schedule + sinks) must carry typed PipeCapTerms.
    assert all(stage.caps for stage in all_stages), [s.stage_id for s in all_stages if not s.caps]

    by_id = {stage.stage_id: stage for stage in all_stages}
    expected_stages = {
        "gather0", "gather1", "publish0", "publish1", "qk_load", "qk", "scores",
        "score_read", "softmax", "probability", "pv_load", "pv", "pv_store",
        "accum_read", "accum", "accum_store",
    }
    assert expected_stages <= set(by_id)

    # gather0/1 carry gather_cold_bw hbm_r cap scaled per active AIV.
    gather_bw = hw.gather_cold_bw(SHAREDKV_WIDTH * 2).value
    expected_gather_rate = gather_bw / (arch.aiv_count * 1000.0)
    for name in ("gather0", "gather1"):
        assert any(c.pipe == "hbm_r" and c.max_rate == pytest.approx(expected_gather_rate) for c in by_id[name].caps)
        assert any(c.pipe == "mte2_aiv" for c in by_id[name].caps)
    # Fixpipe, MTE1, MTE2_AIC, MTE3, and AIV (P07+P08 on softmax) are all capped.
    assert any(c.pipe == "mte1" for c in by_id["qk"].caps)
    assert any(c.pipe == "mte1" for c in by_id["pv"].caps)
    assert any(c.pipe == "fixpipe" for c in by_id["scores"].caps)
    assert any(c.pipe == "fixpipe" for c in by_id["pv_store"].caps)
    assert any(c.pipe == "mte2_aic" for c in by_id["qk_load"].caps)
    assert any(c.pipe == "mte3" for c in by_id["accum_store"].caps)
    softmax_cap = next(c.max_rate for c in by_id["softmax"].caps if c.pipe == "aiv")
    accum_cap = next(c.max_rate for c in by_id["accum"].caps if c.pipe == "aiv")
    if hw.soc_arch == "A5":
        # On A5, P08 SFU (77.3G) is slower than P07 ALU (91.7G), so softmax AIV cap is strictly below accum.
        assert softmax_cap < accum_cap
    assert _replay_ms(op, hw, program) > 0

    # A5 CFA decode and prefill also run legally.
    if hw.soc_arch == "A5":
        cfa_op = _sharedkv_native_decode_op(batch=2, context=529, ratio=SHAREDKV_CFA_RATIO)
        cfa_prog = SHAREDKV_DESCRIPTOR.kernel.build_program(cfa_op, hw)
        assert _replay_ms(cfa_op, hw, cfa_prog) > 0
        prefill_op = _sharedkv_prefill_op(head_dim=128)
        prefill_prog = SHAREDKV_DESCRIPTOR.kernel.build_program(prefill_op, hw)
        assert _replay_ms(prefill_op, hw, prefill_prog) > 0


@pytest.mark.parametrize(("sku", "head_dim", "expected_amp"), (
    (_A3_9362, 128, 2.0),         # 256B row on 512B burst -> 2.00x
    (_A3_9362, 192, 512 / 384),   # 384B row on 512B burst -> 1.333x
    (_A5_9582, 192, 512 / 384),   # 384B row on 256B burst -> 1.333x
))
def test_sharedkv_random_gather_aligns_per_row_burst(sku: str, head_dim: int, expected_amp: float) -> None:
    hw = resolve_hardware_env(sku)
    burst = hw.microarch.value.hbm_burst_granule_bytes
    row_bytes = head_dim * 2
    op = _sharedkv_prefill_op(head_dim=head_dim, cmp_ratio=4.0, suffix=32)
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    gathers = [
        access
        for stage, _ in program.stage_runs()
        if stage.stage_id.startswith("gather")
        for access in stage.hbm_accesses
        if access.operand_port == Slot.of(PortName("cmp_kv"))
    ]
    assert gathers
    for access in gathers:
        rows = access.logical_bytes // row_bytes
        assert access.logical_bytes == rows * row_bytes
        assert access.dram_service_bytes == rows * align_up(row_bytes, burst)
        assert access.dram_service_bytes / access.logical_bytes == pytest.approx(expected_amp)
        assert access.dram_service_bytes > align_up(access.logical_bytes, burst)


def test_sharedkv_rejects_ratio_one_compressed_pseudo_branch() -> None:
    hw = resolve_hardware_env(_A3_9362)
    # Non-native or prefill call with cmp_ratio=1 and suffix_tokens>0 is rejected.
    bad_prefill = _sharedkv_prefill_op(head_dim=128, cmp_ratio=1.0, suffix=32)
    with pytest.raises(ValueError, match="sharedkv_invalid_geometry"):
        SHAREDKV_DESCRIPTOR.kernel.build_program(bad_prefill, hw)

    # Native decode with ratio=1 but nonzero suffix_tokens or cmp_kv port is rejected.
    swa_op = _sharedkv_native_decode_op(batch=2, context=529, ratio=1)
    assert swa_op.spec.kind == "attention"
    bad_suffix = replace(
        swa_op, spec=replace(swa_op.spec, sharedkv=Slot.of(replace(swa_op.spec.sharedkv.value, suffix_tokens=16))),
    )
    with pytest.raises(ValueError, match="sharedkv_invalid_geometry"):
        SHAREDKV_DESCRIPTOR.kernel.build_program(bad_suffix, hw)

    cfa_op = _sharedkv_native_decode_op(batch=2, context=529, ratio=SHAREDKV_CFA_RATIO)
    assert cfa_op.spec.kind == "attention"
    bad_native_ratio = replace(
        cfa_op,
        spec=replace(
            cfa_op.spec,
            sharedkv=Slot.of(SharedKvParams(
                prefix_tokens=SHAREDKV_WINDOW, suffix_tokens=4, shared_batch_size=2,
                prefix_reuse_applied=False, scratch_policy="resident", cmp_ratio=2,
            )),
        ),
    )
    with pytest.raises(ModelingError, match="sharedkv_decode_geometry_unsupported"):
        SHAREDKV_DESCRIPTOR.kernel.build_program(bad_native_ratio, hw)

    # Pure SWA decode (ratio=1, suffix_tokens=0, no cmp_kv) remains valid on A3 and A5.
    for sku in (_A3_9362, _A5_9582):
        env = resolve_hardware_env(sku)
        prog = SHAREDKV_DESCRIPTOR.kernel.build_program(swa_op, env)
        assert _replay_ms(swa_op, env, prog) > 0
