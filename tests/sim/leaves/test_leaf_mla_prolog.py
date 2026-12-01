# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MLA prolog typing, physical traffic, and executed roofline regressions."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.mla_prolog import MLA_PROLOG_LEAF
from mindie_agent.sim.schema.step import StepRequest

FUSION = "mla_prolog_fusion"


def _op(*, tokens=1, heads=1, weight=0, cache=0, dtype="bf16", v4=False,
        mode="paged", norm_output=False, streams=None):
    abi = ResolvedAbiCapability(
        f"vllm_ascend_mla_prolog_v{4 if v4 else 3}", f"aclnnMlaPrologV{4 if v4 else 3}WeightNz",
        True, None, "aclnn", "stack_policy", None, active_feature_flags=frozenset({FUSION}),
    )
    params = MlaPrologParams(1024, 1536, 512, 128, 64, weight, cache, int(cache == 1),
                            cache_mode=mode, emit_query_norm_out=norm_output)
    spec = AttentionKernelSpec(variant="mla_prolog", query_tokens=tokens, num_q_heads=heads,
                               sequences=((tokens, tokens),), prolog=params, query_dtype=dtype)
    port = TensorPortContract("query", "ND", "bf16", (tokens, heads, 512), (tokens, heads, 512),
                              tokens * heads * 1024, tokens * heads * 1024)
    return PhysicalKernelOp((0, 0, 0, "mla_prolog"), ("mla_prolog",), "mla_prolog", abi, (), (),
                            spec, 0, None, 0, "eager", (), (), output_ports=(port,), stream_overlap=streams)


@pytest.fixture(scope="module")
def replay_context():
    registry = DefaultLeafFamilyRegistry((MLA_PROLOG_LEAF,))
    case = compose_case("qwen3-32b", "A3", layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    bound = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, bound)
    plan = spine.compile_physical_plan(graph, bound.hardware)
    return spine, graph, plan, spine._physical[plan.physical_plan_sha256]


def _evaluate(replay_context, op, hw):
    spine, graph, base, execution = replay_context
    plan = replace(base, hardware_env=hw, kernels_by_rank=((0, (op,)),))
    return evaluate_plan(plan, graph, execution.case, execution.rewritten, "model", primitives=spine.primitives,
                         primitive_table=spine.primitive_table, registry=spine.leaf_registry, lower=spine.lower_kernel)


def test_fusion_ownership_and_real_split_n_work(replay_context):
    spine, _, plan, _ = replay_context
    assert spine.leaf_registry.feature_owner(FUSION) is MLA_PROLOG_LEAF
    hw = plan.hardware_env
    hw = replace(hw, microarch=replace(hw.microarch, l2_bytes=0, hbm_burst_granule_bytes=128))
    stream = StreamOverlapContract(0, "compute_main", aic_core_partition=(0,), aiv_core_partition=(0,))
    op = _op(streams=stream)
    leaf = spine.lower_kernel(op, hw).source
    work = leaf.total_work
    matrix_widths = ((1536, 1024), (576, 1024), (192, 1536), (512, 128))
    useful = sum(2 * n * k for n, k in matrix_widths)
    assert leaf.useful_flops == (("bf16", useful),)
    assert work.aic_flops == (("bf16", 16 * useful),)
    assert work.aiv_ops_by_dtype == (("fp32", 5 * (1536 + 512) + 2 * 64 * 6),)
    assert work.fixpipe_bytes == 2 * (1536 + 576 + 192 + 512)
    assert work.hbm_read_bytes == sum((2048 + 3145728, 2048 + 1179648, 1280, 1024,
                                      3072, 3072, 3072 + 589824, 384, 256 + 131072))
    assert work.hbm_write_bytes == sum((3072, 1152, 1152, 3072, 384, 128, 1024))
    assert leaf.emitted_ports == op.output_ports
    assert leaf.stream_overlap == stream
    assert leaf.memory_delta.l2_hit_bytes == 0
    assert leaf.memory_delta.l2_miss_bytes == work.total_hbm_bytes
    assert leaf.use_c11_wave_accel
    phase, = leaf.branches[0].tile_waves[0].phases
    edges = {(edge.src_stage, edge.dst_stage) for edge in phase.sync_edges}
    assert ("mm1_cq_fixpipe_gm", "cq_norm_mte2_aiv:0") in edges
    assert ("cq_norm_mte3_gm", "mm3_qc_qr_mte2_aic:0") in edges
    assert ("mm3_qc_qr_fixpipe_gm", "mm4_w_uk_mte2_aic:0") in edges
    assert ("mm2_ckv_kr_fixpipe_gm", "kv_cache_mte2_aiv:0") in edges
    evaluated = _evaluate(replay_context, op, hw)
    receipt, = evaluated.kernels
    assert receipt.hbm_read_bytes == work.hbm_read_bytes
    assert receipt.hbm_write_bytes == work.hbm_write_bytes
    assert receipt.issued_work.fixpipe_bytes == work.fixpipe_bytes
    assert receipt.duration_us >= receipt.l_star_us >= leaf.lineage.theoretical_bound.l_star_us
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.active_feature_flags == frozenset({FUSION})
    assert receipt.mfu == pytest.approx(useful / (hw.native_cube_peak_tflops("bf16") * 1e6 * receipt.duration_us))
    assert receipt.vec_mfu == pytest.approx(work.vector_time_us(dict(hw.vector_peaks_tflops)) / receipt.duration_us)
    read_mbu = work.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1e3 * receipt.duration_us)
    write_mbu = work.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1e3 * receipt.duration_us)
    assert receipt.read_mbu == pytest.approx(read_mbu)
    assert receipt.write_mbu == pytest.approx(write_mbu)
    alpha = hw.microarch.hbm_rw_alpha
    assert receipt.mbu == pytest.approx(max(read_mbu + alpha * write_mbu, write_mbu + alpha * read_mbu))
    assert receipt.link_bytes == receipt.link_util == 0
    assert receipt.fabric_tier == "none"
    assert evaluated.summary.l_star_step_us <= evaluated.summary.step_span_us


@pytest.mark.parametrize(("sku", "weight", "cache", "v4"), (
    ("Ascend910B4", 2, 3, False),
    ("Ascend910_9362", 2, 1, False),
    ("Ascend950DT_9582", 0, 0, False),
    ("Ascend950DT_9582", 3, 3, True),
    ("Ascend950DT_9582", 4, 3, True),
))
def test_conservation_on_admitted_architectures(replay_context, sku, weight, cache, v4):
    hw = resolve_hardware_env(sku)
    op = _op(tokens=65, heads=8, weight=weight, cache=cache, v4=v4, norm_output=True)
    receipt, = _evaluate(replay_context, op, hw).kernels
    assert receipt.duration_us >= receipt.l_star_us > 0
    assert all(isfinite(value) and 0 <= value <= 1 for value in (
        receipt.mfu, receipt.vec_mfu, receipt.mbu, receipt.link_util,
    ))
    assert receipt.hbm_read_bytes > receipt.hbm_write_bytes > 0
    assert receipt.issued_work.fixpipe_bytes > 0
    assert receipt.link_bytes == receipt.link_util == 0
    projection_precision = {0: "bf16", 2: "int8", 3: "mxfp8", 4: "fp8_e4m3"}[weight]
    assert {dtype for dtype, _ in receipt.issued_work.aic_flops} == {"bf16", projection_precision}


def test_paged_and_contiguous_cache_are_typed(replay_context):
    _, _, plan, _ = replay_context
    kernel = MLA_PROLOG_LEAF.kernel
    op = _op(tokens=8, heads=8, weight=2, cache=3, norm_output=True)
    paged = kernel.build_program(op, plan.hardware_env)
    contiguous = kernel.build_program(replace(op, spec=replace(op.spec, prolog=replace(
        op.spec.prolog, draft_cache_contiguous=True))), plan.hardware_env)
    def cache_read(program):
        return next(stage.hbm_accesses[0] for stage, _ in program.stage_runs()
                    if stage.stage_id == "kv_cache_mte2_aiv:0")

    assert cache_read(paged).logical_bytes == cache_read(contiguous).logical_bytes + 8
    assert paged.total_work.aic_flops == contiguous.total_work.aic_flops
    assert paged.total_work.hbm_write_bytes == contiguous.total_work.hbm_write_bytes


def test_idle_rank_has_no_physical_work(replay_context):
    _, _, plan, _ = replay_context
    program = MLA_PROLOG_LEAF.kernel.build_program(_op(tokens=0, weight=2), plan.hardware_env)
    assert not tuple(program.stage_runs())
    assert program.total_work.total_hbm_bytes == program.total_work.total_aic_flops == 0
    assert program.total_work.total_aiv_ops == program.total_work.fixpipe_bytes == 0
    assert program.lineage.theoretical_bound.l_star_us == 0


def test_declined_binding_cannot_reenable_fusion(replay_context):
    _, _, plan, _ = replay_context
    op = _op(weight=2)
    op = replace(op, abi_binding=replace(op.abi_binding, abi_available=False))
    with pytest.raises(ValueError, match="requires_resolved_native_abi"):
        MLA_PROLOG_LEAF.kernel.build_program(op, plan.hardware_env)


def test_resident_normalization_read_is_served_by_l2(replay_context):
    spine, _, _, _ = replay_context
    hw = resolve_hardware_env("Ascend910_9362")
    l2_rate = hw.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s")
    assert l2_rate > 0 and hw.microarch.l2_bytes > 0
    rates = dict(hw.microarch.pipe_rates_per_s)
    rates["l2"] = l2_rate
    hw = replace(hw, microarch=replace(hw.microarch, pipe_rates_per_s=tuple(sorted(rates.items()))))
    stream = StreamOverlapContract(0, "compute_main", aic_core_partition=(0,), aiv_core_partition=(0,))
    op = _op(streams=stream, tokens=2)
    program = spine.lower_kernel(op, hw).source
    hot, = (access for stage, _ in program.stage_runs() for access in stage.hbm_accesses if access.hit_bytes)
    assert hot.direction == "read"
    assert hot.hit_bytes == hot.logical_bytes == 2 * 1536 * 2
    assert hot.miss_bytes == hot.dram_service_bytes == 0
    receipt, = _evaluate(replay_context, op, hw).kernels
    assert receipt.l2_hit_bytes == program.memory_delta.l2_hit_bytes == hot.hit_bytes
    assert receipt.hbm_read_bytes == program.memory_delta.hbm_read_bytes
    assert receipt.l_star_us <= receipt.duration_us


@pytest.mark.parametrize(("dtype", "weight"), (("fp16", 0), ("mxfp4", 6)))
def test_unsupported_native_precision_is_rejected(replay_context, dtype, weight):
    _, _, plan, _ = replay_context
    with pytest.raises(ValueError, match=r"mla_prolog_unsupported_(unquantized_dtype|quant_modes)"):
        MLA_PROLOG_LEAF.kernel.build_program(_op(dtype=dtype, weight=weight), plan.hardware_env)


def test_split_m_preserves_per_branch_rows_and_owners():
    hw = resolve_hardware_env("Ascend950DT_9582")
    stream = StreamOverlapContract(0, "compute_main", aic_core_partition=(1, 3),
                                   aiv_core_partition=(2, 3, 6, 7))
    op = _op(tokens=8193, heads=128, weight=3, cache=3, v4=True, streams=stream)
    op = replace(op, spec=replace(op.spec, prolog=replace(op.spec.prolog, hidden_size=7168)))
    program = MLA_PROLOG_LEAF.kernel.build_program(op, hw)
    first, second = program.branches
    assert tuple(wave.phases[0].repeat_count for wave in first.tile_waves) == (32, 1)
    assert tuple(wave.phases[0].repeat_count for wave in second.tile_waves) == (32,)
    for branch, owner in zip(program.branches, (1, 3), strict=True):
        placements = {place.units for wave in branch.tile_waves for stage, _ in wave.stage_runs()
                      for place in stage.placement if place.pipe == "aic"}
        assert placements == {(owner,)}
    assert dict(program.useful_flops)["bf16"] == 2 * 8193 * 128 * 512 * 128
