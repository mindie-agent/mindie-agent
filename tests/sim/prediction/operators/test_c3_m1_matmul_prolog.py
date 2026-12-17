# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Synthetic matrix geometry and direct physical service invariants."""

from collections.abc import Iterator
from dataclasses import replace
from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, WavePhaseSpec
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MxQuantEpilogueParams
from mindie_agent.sim.ir.op_enums import TransferPipe
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, matrix_geometry_flops
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_load_cap
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import live_npu_enabled

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _matrix(spec: MatrixKernelSpec, symbol: str = symbols.Matmul) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "gemm"), ("gemm",), "matrix", abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )

_BMM = "torch_npu.npu_transpose_batchmatmul"
_QUANT_BMM = "torch_npu.npu_transpose_quant_batchmatmul"
_A3_WIDE = "Ascend910_9382"
_DYNAMIC = MatrixKernelSpec(
    m=1, n=1024, k=1024, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8, compute_dtype=DTypeCode.INT8,
    activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
)
_MX = replace(_DYNAMIC, dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3,
              compute_dtype=DTypeCode.FP8_E4M3, activation_scale_format=DTypeCode.FP8_E8M0,
              weight_scale_format=DTypeCode.FP8_E8M0)


def _quant(spec: MatrixKernelSpec, symbol: str = symbols.QuantBatchMatmulV3) -> PhysicalKernelOp:
    return replace(_matrix(spec, symbol), family="mx_quant_matrix")


def _run(sku: str, op: PhysicalKernelOp) -> tuple[LeafExecutionProgram, float]:
    hw = resolve_hardware_env(sku)
    descriptor = MATRIX_DESCRIPTOR if op.family == "matrix" else MX_QUANT_MATRIX_DESCRIPTOR
    leaf = descriptor.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "matrix", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    assert 0 < leaf.lineage.theoretical_bound.l_star_us <= done.time * 1000 + 1e-9
    return leaf, done.time


def _stages(leaf: LeafExecutionProgram) -> Iterator[tuple[LeafStageSpec, int]]:
    for stage in leaf.stages:
        yield stage, 1
    for wave in leaf.tile_waves:
        for phase in wave.phases:
            for stage in phase.stages:
                yield stage, phase.repeat_count


def _units(leaf: LeafExecutionProgram, pipe: str) -> set[int]:
    return {unit for stage, _ in _stages(leaf) for p in stage.placement if p.pipe == pipe for unit in p.units}


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned Ascend die")
def test_live_transposed_bmm_and_per_token_int8() -> None:
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    sku = torch.npu.get_device_name(torch.npu.current_device())
    assert sku in {_A3, _A3_WIDE, _A5}, f"unsupported hardware for this live contract: {sku}"
    m, heads, k, n = 3, 32, 128, 128
    x = (torch.arange(m * heads * k).reshape(m, heads, k) % 5 - 2).float()
    w = (torch.arange(heads * k * n).reshape(heads, k, n) % 7 - 3).float()
    y = npu.npu_transpose_batchmatmul(
        x.bfloat16().npu(), w.bfloat16().npu(), perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2),
    )
    expected = torch.bmm(x.transpose(0, 1), w).transpose(0, 1)
    torch.testing.assert_close(y.cpu().float(), expected, rtol=0, atol=0)
    a = x[:, 0].contiguous()
    scale_b = torch.full((n,), 0.25, dtype=torch.float32)
    scale_a = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32)
    out = npu.npu_quant_matmul(
        a.to(torch.int8).npu(), w[0].to(torch.int8).npu(), scale_b.npu(),
        pertoken_scale=scale_a.npu(), output_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(out.cpu().float(), (a @ w[0]) * scale_b * scale_a[:, None], rtol=0, atol=0)
    leaf, _ = _run(sku, _matrix(MatrixKernelSpec(m=m, batch_groups=heads, k=k, n=n, transpose_b=False,
                                                layout_b="ND"), _BMM))
    assert leaf.total_work.hbm_read_bytes >= w.numel() * y.element_size()
    assert leaf.total_work.hbm_write_bytes == y.numel() * y.element_size()
    quant, _ = _run(sku, _quant(replace(_DYNAMIC, m=m, k=k, n=n, transpose_b=False, layout_b="ND")))
    assert quant.total_work.fixpipe_bytes == out.numel() * 4


@pytest.mark.parametrize(("sku", "owners"), [(_A3, 20), (_A3_WIDE, 24), (_A5, 32)])
def test_transposed_bmm_preserves_independent_fractals_and_banks(sku: str, owners: int) -> None:
    issued = []
    for rows in (1, 16, 17):
        spec = MatrixKernelSpec(m=rows, n=128, k=512, padded_m=ceil(rows / 16) * 16,
                                layout_b="ND", transpose_b=False, batch_groups=128)
        leaf, _ = _run(sku, _matrix(spec, _BMM))
        assert leaf.shipping_tiling.value.active_cores == owners
        assert leaf.memory_delta.workspace_peak_bytes == 0
        assert leaf.total_work.hbm_read_bytes == 128 * (rows + 128) * 512 * 2
        assert leaf.total_work.hbm_write_bytes == 128 * rows * 128 * 2
        assert matrix_geometry_flops(spec) == dict(leaf.useful_flops.value)["bf16"] == 2 * rows * 128 * 128 * 512
        issued.append(leaf.total_work.total_aic_flops)
    assert issued[0] == issued[1] == issued[2] // 2


@pytest.mark.parametrize("sku", [_A3_WIDE, _A5])
def test_per_token_mix_has_one_output_write_and_correct_intermediate_path(sku: str) -> None:
    spec = replace(_DYNAMIC, has_bias=True)
    leaf, _ = _run(sku, _quant(spec))
    work = leaf.total_work
    assert leaf.lineage.core_type == "MIX"
    assert all(stage.stage_id != "trans_quant_param_v2" for stage, _ in _stages(leaf))
    assert work.fixpipe_bytes == 4 * spec.m * spec.n
    assert work.mte3_bytes == 2 * spec.m * spec.n
    assert work.total_aiv_ops == 6 * spec.m * spec.n
    cubes = _units(leaf, "aic")
    vectors = _units(leaf, "aiv")
    if sku == _A5:
        assert len(vectors) == 2 * len(cubes)
        assert not leaf.memory_delta.workspace_peak_bytes
        assert not work.mte2_aiv_bytes
        assert work.hbm_write_bytes == work.mte3_bytes
    else:
        assert vectors == {2 * cube for cube in cubes}
        assert 0 < leaf.memory_delta.workspace_peak_bytes <= 50 * 1024**2
        assert work.mte2_aiv_bytes == 4 * spec.m * spec.n
        assert work.hbm_write_bytes == work.mte3_bytes + work.fixpipe_bytes


def test_static_quant_parameter_conversion_single_scalar_cost() -> None:
    static = replace(_DYNAMIC, activation_scale_format="", output_dtype=DTypeCode.FP16)
    leaf, _ = _run(_A5, _quant(static))
    stage, = (stage for stage, _ in _stages(leaf) if stage.stage_id == "trans_quant_param_v2")
    hw = resolve_hardware_env(_A5)
    rate = hw.primitive_band("P11_simt", "simt_ops_per_s_per_aiv").value_or(hw.microarch.value.clock_hz)
    assert stage.latency_ms == pytest.approx(static.n * 38 * 1000 / rate)
    assert stage.work.mte3_bytes == stage.work.hbm_write_bytes == 8 * static.n
    assert stage.work.hbm_read_bytes == 4 * static.n


@pytest.mark.parametrize("k", [4096, 14336])
def test_block_fp8_partial_publication_for_each_scale_group(k: int) -> None:
    spec = replace(_MX, k=k, m=16, n=128, activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
                   mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=128, activation_scale_group_size=128)))
    leaf, _ = _run(_A5, _quant(spec))
    assert leaf.total_work.fixpipe_bytes == 4 * spec.m * spec.n * (k // 128)
    assert leaf.total_work.total_aiv_ops == 2 * spec.m * spec.n * (k // 128)
    assert not leaf.memory_delta.workspace_peak_bytes


def test_mx_unpack_writes_expanded_payload_and_transposed_scale_pairs_to_l1() -> None:
    spec = replace(_MX, dtype_b=DTypeCode.FP4_E2M1)
    leaf, _ = _run(_A5, _quant(spec))
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value
    peaks = dict(hw.vector_peaks_tflops)
    vector_peak = peaks["vector"]
    fp32_peak = peaks.get("fp32") or vector_peak
    overlay = dict(hw.rate_overlay.value.rates) if hw.rate_overlay.present else {}
    alu_per_aiv = (overlay.get("vector") or arch.chip_pipe_rate("vector")) / arch.aiv_count
    cast_per_aiv = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv").value
    expected_cast_ops = spec.k * spec.n * (alu_per_aiv / cast_per_aiv) * (fp32_peak / vector_peak)
    assert leaf.tile_waves
    assert not leaf.memory_delta.workspace_peak_bytes
    # WQBMM CopyWeightMxScaleGmToUb -> TransMxScaleNdToDnVf -> CopyWeightMxScaleUbToL1.
    weight_scales = spec.k * spec.n // 32
    assert sum(term.amount * count for stage, count in _stages(leaf)
               for term in stage.work.extended if term.pipe == TransferPipe.MTE3_UB_L1.value) == spec.k * spec.n + weight_scales
    assert 0 < leaf.total_work.total_aiv_ops < spec.k * spec.n
    assert leaf.total_work.total_aiv_ops == pytest.approx(expected_cast_ops + weight_scales // 2)
    assert leaf.total_work.mte2_aiv_bytes == spec.k * spec.n // 2 + weight_scales
    assert leaf.total_work.mte2_aic_bytes == (spec.k + spec.k // 32) * ceil(spec.n / leaf.shipping_tiling.value.tile_n)
    assert len(_units(leaf, "aiv")) == 2 * len(_units(leaf, "aic"))


def test_transposed_quant_bmm_native_scale_pair_read() -> None:
    spec = replace(_MX, batch_groups=32, m=3, k=128, n=512, transpose_b=False, layout_b="ND")
    leaf, _ = _run(_A5, _quant(spec, _QUANT_BMM))
    assert not leaf.total_work.total_aiv_ops
    assert leaf.total_work.total_aic_flops == 2 * 32 * 16 * 128 * 512
    assert leaf.total_work.hbm_read_bytes >= 32 * (3 + 512) * (128 + 4)
    assert not leaf.memory_delta.workspace_peak_bytes


@pytest.mark.parametrize("dtype", [DTypeCode.INT4, DTypeCode.INT8])
def test_weight_only_antiquant_uses_paired_vector_and_correct_destination(dtype: DTypeCode) -> None:
    spec = MatrixKernelSpec(m=1, n=2048, k=1024, dtype_b=dtype, weight_scale_format=DTypeCode.BF16)
    a3, _ = _run(_A3, _matrix(spec, symbols.WeightQuantBatchMatmulV2))
    a5, _ = _run(_A5, _matrix(spec, symbols.WeightQuantBatchMatmulV2))
    assert a3.memory_delta.workspace_peak_bytes > 0
    assert a3.total_work.mte3_bytes == 2 * spec.k * spec.n
    assert a3.total_work.total_aiv_ops == 5 * spec.k * spec.n
    assert not a5.memory_delta.workspace_peak_bytes
    assert sum(term.amount for term in a5.total_work.extended if term.pipe == "mte3_ub_l1") == 2 * spec.k * spec.n


def test_auto_split_k_preserves_useful_work_and_distributes_the_output_tile() -> None:
    spec = MatrixKernelSpec(m=1, n=64, k=8192, layout_b="ND")
    split, split_ms = _run(_A5, _matrix(spec))
    base, base_ms = _run(_A5, _matrix(replace(spec, tile_m=16, tile_n=64, tile_k=128)))
    assert split.shipping_tiling.value.split_k > 1
    assert base.shipping_tiling.value.split_k == 1
    assert split.useful_flops == base.useful_flops
    assert split.total_work.total_aic_flops == base.total_work.total_aic_flops
    assert split_ms < base_ms


def test_a3_load_data_accounts_for_asymmetric_ports() -> None:
    hw = resolve_hardware_env(_A3)
    arch = hw.microarch.value
    left = matrix_load_cap(hw, arch, 1, a_bytes=4096, b_bytes=0, transpose_b=False)
    right = matrix_load_cap(hw, arch, 1, a_bytes=0, b_bytes=4096, transpose_b=False)
    mixed = matrix_load_cap(hw, arch, 1, a_bytes=4096, b_bytes=4096, transpose_b=False)
    assert left.max_rate / right.max_rate == pytest.approx(2, rel=0.02)
    assert 8192 / mixed.max_rate == pytest.approx(4096 / left.max_rate + 4096 / right.max_rate)


def test_msd_and_dual_int4_expand_once_per_operand() -> None:
    a3 = replace(_DYNAMIC, dtype_b=DTypeCode.INT4, m=32)
    msd, _ = _run(_A3, _quant(a3))
    assert dict(msd.total_work.aic_flops)["int4"] == 2 * 2 * a3.m * a3.n * a3.k
    assert msd.total_work.mte3_bytes == a3.m * a3.k + a3.m * a3.n * 2
    assert msd.total_work.fixpipe_bytes == a3.m * a3.n * 4
    a5 = replace(a3, dtype_a=DTypeCode.INT4, compute_dtype=DTypeCode.INT4)
    expanded, _ = _run(_A5, _quant(a5))
    assert expanded.memory_delta.workspace_peak_bytes == (a5.m + a5.n) * a5.k
    assert dict(expanded.total_work.aic_flops)["int8"] == 2 * a5.m * a5.n * a5.k


def _prolog(
    quant: int = 2, cache: int = 3, tokens: int = 1, symbol: str = symbols.MlaPrologV3,
    *, expansion: tuple[str, ...] = (),
) -> PhysicalKernelOp:
    from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams

    prolog = MlaPrologParams(7168, 1536, 512, 128, 64, weight_quant_mode=quant,
                            kv_cache_quant_mode=cache, query_quant_mode=int(cache == 1))
    dtype = {0: DTypeCode.BF16, 2: DTypeCode.INT8, 3: DTypeCode.FP8_E4M3}[quant]
    spec = AttentionKernelSpec(variant="mla_prolog", query_tokens=tokens, num_q_heads=128,
                               query_dtype=dtype, prolog=Slot.of(prolog))
    abi = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
                                device_kernel_expansion=expansion)
    return PhysicalKernelOp((0, 0, 0, "prolog"), ("prolog",), "mla_prolog", abi, (), (), spec,
                            0, EMPTY_SLOT, 0, "eager", (), ())


def _prolog_stages(sku: str, op: PhysicalKernelOp) -> WavePhaseSpec:
    from mindie_agent.sim.prediction.operators.mla_prolog.leaf import MLA_PROLOG_LEAF

    hw = resolve_hardware_env(sku)
    leaf = MLA_PROLOG_LEAF.kernel.build_program(op, hw)
    assert sum(dict(leaf.useful_flops.value).values()) == matrix_geometry_flops(op.spec)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "prolog", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    return leaf.branches[0].tile_waves[0].phases[0]


@pytest.mark.parametrize(("sku", "quant", "vectors"), [(_A3_WIDE, 2, 44), (_A5, 3, 64)])
def test_dequant_opt_pairs_mm3_owners_and_streams_into_mm4(sku: str, quant: int, vectors: int) -> None:
    phase = _prolog_stages(sku, _prolog(quant=quant))
    for prefix in ("qc_dequant_vector:", "query_rope_vector:"):
        owners = {u for stage in phase.stages if stage.stage_id.startswith(prefix)
                  for mask in stage.placement if mask.pipe == "aiv" for u in mask.units}
        assert len(owners) == vectors
    assert any(edge.src_stage == "qc_dequant_mte3_gm:0" and edge.dst_stage.startswith("mm4_w_uk_mte2_aic:0")
               for edge in phase.sync_edges)
    if sku == _A3_WIDE:
        handoff_ms = sum(stage.latency_ms for stage in phase.stages
                         if stage.stage_id.endswith(":handoff") and stage.stage_id.count(":") == 1)
        assert handoff_ms * 1000 >= 4.6
    cache = next(stage for stage in phase.stages if stage.stage_id == "kv_cache_mte3_gm:0")
    assert sum(access.logical_bytes for access in cache.hbm_accesses) == 512 + 16 + 128
    assert sum(access.aligned_bytes for access in cache.hbm_accesses) >= 512 + 32 + 128


def test_mla_cube_cap_normalizes_p06_to_engine_chip_time() -> None:
    from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import _LeafRates

    hw = resolve_hardware_env(_A3)
    binding = hw.primitive_binding
    p06 = hw.primitive_band("P06_mmad", "cube_only_rate", mode="int8").value
    cap = _LeafRates.from_hardware(hw).cube_cap("int8")
    assert cap is not None
    assert cap.max_rate == pytest.approx(p06 / (hw.native_cube_peak_tflops("int8") * 1e12))
    entries = tuple(replace(row, value=row.value / 2)
                    if row.band.value == "P06_mmad.int8.cube_only_rate.p50" else row for row in binding.band_entries)
    half = replace(hw, primitive_binding=replace(binding, band_entries=entries))
    slower = _LeafRates.from_hardware(half).cube_cap("int8")
    assert slower is not None and 1 / slower.max_rate == pytest.approx(2 / cap.max_rate)


def test_mlapo_fuses_down_projection_and_keeps_three_matrix_products() -> None:
    phase = _prolog_stages(_A3_WIDE, _prolog(2, 0, symbol="aclnnMlaPreprocess"))
    cube = [s for s in phase.stages if s.work.total_aic_flops]
    assert {s.stage_id.split(":")[0] for s in cube} == {"mm1_wdqkv_cube", "mm2_wuq_cube", "mm3_wuk_cube"}
    assert len([s for s in cube if s.stage_id.startswith("mm1_wdqkv_cube:")]) == 24
    names = {s.stage_id for s in phase.stages}
    assert {"quant1_vector", "dequant1_vector", "dequant2_vector", "cq_norm_vector"} <= names
    assert "rmsnorm_quant1_vector" not in names


def test_explicit_a5_dsl_uses_split_qa_and_narrow_kva() -> None:
    from mindie_agent.sim.prediction.operators.mla_prolog.leaf import ABI_V4_NZ
    from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import _a5_matrix_tile

    dsl = _prolog_stages(_A5, _prolog(0, 0, 16, symbol=ABI_V4_NZ, expansion=("mla_prolog_v2",)))
    assert len([s for s in dsl.stages if s.stage_id.startswith("mm1_cq_cube:")]) == 32
    assert len([s for s in dsl.stages if s.stage_id.startswith("mm2_ckv_kr_cube:")]) == 18
    assert _a5_matrix_tile("mm1_cq", 1, 7168, "mxfp8")[0] == 64
    assert _a5_matrix_tile("mm3_qc_qr", 1, 1536, "mxfp8")[0] == 128


def test_explicit_transpose_quant_inputs_retain_each_mx_pair_once() -> None:
    from math import prod

    from mindie_agent.sim.ir.leaf_linkage import TensorPortContract

    spec = replace(_MX, batch_groups=4, m=1, k=4096, n=1024, transpose_b=False, layout_b="ND")
    inputs = (
        ("payload", DTypeCode.FP8_E4M3, (1, 4, 4096)),
        ("activation_scales", DTypeCode.FP8_E8M0, (1, 4, 64, 2)),
        ("weight", DTypeCode.FP8_E4M3, (4, 4096, 1024)),
        ("x2_scale", DTypeCode.FP8_E8M0, (4, 64, 1024, 2)),
    )
    ports = tuple(TensorPortContract(name, "ND", dtype, shape, shape, prod(shape), prod(shape))
                  for name, dtype, shape in inputs)
    op = replace(_quant(spec, _QUANT_BMM), input_ports=ports)
    leaf, _ = _run(_A5, op)
    reads = {port.port_name: 0 for port in ports}
    for stage, count in _stages(leaf):
        for access in stage.hbm_accesses:
            if access.direction == "read":
                reads[access.operand_port.value.value] += count * access.miss_bytes
    assert reads == {port.port_name: port.physical_bytes for port in ports}


def test_mlapo_descale_slices_do_not_share_credits() -> None:
    from mindie_agent.sim.ir.bindings import PortName
    from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
    from mindie_agent.sim.ir.physical_plan import _kernel_claims
    from mindie_agent.sim.ir.subgraph_conservation import SubgraphDemandEntry, SubgraphScaleDemand

    raw_op = _prolog(2, 0, symbol="aclnnMlaPreprocess")
    op = replace(raw_op, abi_binding=replace(raw_op.abi_binding, abi_id="MlaPreprocess",
                                            implementation_id="ascend_mla_prolog_v3"))
    down, latent, up = 1536, 512 + 64, 128 * (128 + 64)
    entries = []
    for role, channels in (("weight_dq", down), ("weight_dkv_kr", latent), ("weight_uq_qr", up)):
        need = SubgraphScaleDemand("weight", "bf16", "shard_local_requant", 2 * channels, 2 * channels,
                                   group_size=0, binding=Slot.of(PortName(role)))
        entries.append(SubgraphDemandEntry(0, 0, 0, role, "scale", required_scale_bytes=channels * 2,
                                          scale_demands=(need,)))
    for missing in (0, 128):
        sizes = (latent + down - missing, up)
        ports = tuple(TensorPortContract(f"descale_{i}", "ND", DTypeCode.FP32, (n,), (n,), 4*n, 4*n)
                      for i, n in enumerate(sizes))
        unbound = _kernel_claims(replace(raw_op, input_ports=ports), entries)
        assert [claim.scale_bytes for claim in unbound] == [0, 0, 0]
        claims = _kernel_claims(replace(op, input_ports=ports), entries)
        assert [claim.scale_bytes for claim in claims] == [2 * (down - missing), 2 * latent, 2 * up]

@pytest.mark.parametrize(("sku", "sector", "burst"), [(_A3_WIDE, 512, 128), (_A5, 128, 256)])
@pytest.mark.parametrize("k", [1024, 7168])
def test_k_panel_scale_service_distinguishes_l2_sector_and_dram_burst(
    sku: str, sector: int, burst: int, k: int,
) -> None:
    leaf, _ = _run(sku, _quant(replace(_DYNAMIC, k=k)))
    assert len(leaf.tile_waves[0].phases) == 2
    accesses = [(a, count) for stage, count in _stages(leaf) for a in stage.hbm_accesses]
    scales = [(a, count) for a, count in accesses if a.operand_port.present and a.operand_port.value.value == "scale_a"]
    assert all(a.dram_service_bytes >= 0 for a, _ in accesses)
    assert all(a.dram_service_bytes == 0 for a, _ in accesses if a.miss_bytes == 0)
    assert sum(a.miss_bytes * count for a, count in scales) == sector
    assert sum(a.dram_service_bytes * count for a, count in scales) == burst
    assert sum(a.dram_service_bytes * count for a, count in accesses if a.direction == "read") == leaf.total_work.hbm_read_bytes
