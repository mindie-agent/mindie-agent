# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Paged MLA leaf accounting and typed hub replay."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    FlashMlaUbAllocation,
    MlaParams,
    PagedAttentionParams,
)
from mindie_agent.sim.prediction.operators.paged_mla import PAGED_MLA_LEAF
from mindie_agent.sim.prediction.runtime.leaf_lowering import LeafCapacityError
from mindie_agent.sim.schema.step import StepRequest

_REGISTRY = DefaultLeafFamilyRegistry((PAGED_MLA_LEAF,))


@pytest.fixture(scope="module", params=("A2", "A3", "A5"))
def pipeline(request):
    case = compose_case("qwen3-32b", request.param, tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=_REGISTRY)
    step = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(step)
    graph = spine.build_logical_graph(step, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    return spine, plan


def _op(plan, implementation="paged_mla_attention", **options):
    source = plan.kernels_by_rank[0][1][0]
    spec = replace(AttentionKernelSpec(
        variant="paged_mla", num_q_heads=8, head_dim=576, v_head_dim=512, sequences=((1, 64),),
        mla=MlaParams(512, v_head_dim=512), paged=PagedAttentionParams(page_size=128),
    ), **options)
    return replace(source, occurrence_key=(0, 0, 0, "paged_mla_leaf_test"), family="paged_mla", spec=spec, source_logical_ids=(), data_deps=(), control_deps=(),
                   input_ports=(), output_ports=(), workspace_bytes=0, hccl_group=None,
                   abi_binding=replace(source.abi_binding, implementation_id=implementation,
                                       active_feature_flags=frozenset()))


def _program(pipeline, op):
    return _REGISTRY.lookup(op).kernel.build_program(op, pipeline[1].hardware_env)


def _replay(pipeline, op, *, hardware=None):
    spine, baseline = pipeline
    original = spine._physical[baseline.physical_plan_sha256]
    plan = replace(baseline, kernels_by_rank=((op.occurrence_key[2], (op,)),),
                   hardware_env=hardware or baseline.hardware_env)
    receipt = evaluate_plan(
        plan, original.logical, original.case, original.rewritten, "model", primitives=spine.primitives,
        primitive_table=spine.primitive_table, registry=_REGISTRY, lower=spine.lower_kernel,
    )
    assert receipt.summary.l_star_step_us <= receipt.summary.step_span_us
    return receipt.kernels[0]


@pytest.mark.parametrize("precision", ("bf16", "fp16", "w8a8"))
def test_evaluated_directional_accounting_and_exact_peak(pipeline, precision):
    _, plan = pipeline
    op = _op(plan, query_dtype=precision)
    program = _program(pipeline, op)
    receipt = _replay(pipeline, op)
    hw = plan.hardware_env
    cube_dtype = "int8" if precision == "w8a8" else precision
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.compute_ops == 2 * 16 * 64 * (576 + 512)
    assert receipt.useful_flops == 2 * 8 * 64 * (576 + 512)
    assert receipt.issued_work.aic_flops == ((cube_dtype, receipt.compute_ops),)
    assert receipt.issued_work.fixpipe_bytes == 8 * (64 + 512) * 4
    assert receipt.vector_ops == program.total_work.total_aiv_ops > 0
    assert receipt.hbm_read_bytes == 64 * 1152 + 8 * 576 * (1 if precision == "w8a8" else 2)
    assert receipt.hbm_write_bytes == 8 * 512 * 2
    assert receipt.link_bytes == receipt.link_util == 0
    assert receipt.fabric_tier == "none"
    assert receipt.mfu == pytest.approx(receipt.useful_flops / hw.native_cube_peak_tflops(cube_dtype)
                                       / 1e6 / receipt.duration_us)
    assert receipt.vec_mfu == pytest.approx(program.total_work.vector_time_us(dict(hw.vector_peaks_tflops))
                                           / receipt.duration_us)
    assert receipt.read_mbu == pytest.approx(receipt.hbm_read_bytes / hw.microarch.hbm_read_gbps
                                            / 1e3 / receipt.duration_us)
    assert receipt.write_mbu == pytest.approx(receipt.hbm_write_bytes / hw.microarch.hbm_write_gbps
                                             / 1e3 / receipt.duration_us)
    assert receipt.mbu == pytest.approx(max(receipt.read_mbu + hw.microarch.hbm_rw_alpha * receipt.write_mbu,
                                           receipt.write_mbu + hw.microarch.hbm_rw_alpha * receipt.read_mbu))
    assert 0 < receipt.l_star_us <= receipt.duration_us
    assert all(isfinite(metric) for metric in (receipt.mfu, receipt.vec_mfu, receipt.mbu, receipt.link_util))


def _kv_access(program):
    return next(stage for stage, _ in program.stage_runs() if stage.stage_id == "fetch").hbm_accesses[1]


def test_turboquant_rows_and_int8_faquant_rollback(pipeline):
    _, plan = pipeline
    original = _op(plan)
    # H1-5-01: compact V4 and SFA each carry their own row ABI.
    for mode, width in (("turboquant_v4", 258), ("turboquant_sfa", 386)):
        quantized = replace(original, spec=replace(original.spec, fa_quant_mode=mode))
        assert _kv_access(_program(pipeline, quantized)).logical_bytes == 64 * width
        assert _replay(pipeline, quantized).compute_ops > 0
    # H1-5-02: the rollback layer has native rows and no static C8 scale reads.
    quantized = replace(original, spec=replace(original.spec, fa_quant_mode="int8_c8", kv_dtype="int8"))
    native = _program(pipeline, original)
    c8 = _program(pipeline, quantized)
    assert _kv_access(native).logical_bytes == 64 * 1152
    assert _kv_access(c8).logical_bytes == 64 * 640
    assert native.tile_waves[0].phases[0].stages[0].hbm_accesses[0].logical_bytes + 8 * 576 == (
        c8.tile_waves[0].phases[0].stages[0].hbm_accesses[0].logical_bytes)


def test_precision_isolation_and_dsa_index_scale(pipeline):
    _, plan = pipeline
    arch = plan.hardware_env.soc_arch
    integer = _op(plan, "paired_int8_c8_sfa_analytic", variant="dsa_sparse_mla", kv_dtype="int8")
    floating = _op(plan, "paired_fp8_qsfa_analytic", variant="dsa_sparse_mla", kv_dtype="fp8")
    if arch == "A5":
        op = floating
        dtype, scale_dtype, width = "fp8_e4m3", "fp32", 4
    else:
        with pytest.raises(ValueError, match="native_compute_mode_unsupported"):
            _program(pipeline, floating)
        op = integer
        dtype, scale_dtype, width = "int8", "fp16", 2
    port = TensorPortContract("index_k", "ND", dtype, (64, 128), (64, 128), 8192, 8192,
                              "per_token_fp32", scale_dtype, (64,), 64 * width)
    ok = replace(op, input_ports=(port,))
    wrong = replace(op, input_ports=(replace(port, scale_dtype="bf16"),))
    with pytest.raises(ValueError, match="paged_mla_index_k_dtype_mismatch"):
        _program(pipeline, wrong)
    assert _replay(pipeline, ok).issued_work.aic_flops[0][0] == dtype
    stage = _program(pipeline, ok).tile_waves[0].phases[0].stages[0]
    assert stage.hbm_accesses[0].logical_bytes == 8 * 576 + 8192 + 64 * width + (8 * 576 if arch != "A5" else 0)


def test_mrv2_flash_mla_and_deepseek_flashmla(pipeline):
    _, plan = pipeline
    mrv2 = _op(plan, "flash_mla_tnd_pa_bbnd_ntd", variant="flash_mla")
    if plan.hardware_env.soc_arch != "A5":
        with pytest.raises(ValueError, match="paged_mla_a5_implementation_required"):
            _program(pipeline, mrv2)
        return
    mrv2_program = _program(pipeline, mrv2)
    assert _replay(pipeline, mrv2).issued_work.fixpipe_bytes == mrv2_program.total_work.fixpipe_bytes
    sparse = _op(plan, "flash_mla::sparse_decode_fwd", variant="flash_mla", kv_dtype="fp8", num_q_heads=64,
                 paged=PagedAttentionParams(ori_bank_tokens=64, cmp_bank_tokens=64), sequences=((1, 128),))
    work = _program(pipeline, sparse).total_work
    assert work.total_aic_flops == 3 * 8_388_608
    assert work.fixpipe_bytes == 3 * (16_384 + 131_072)
    assert _kv_access(_program(pipeline, sparse)).logical_bytes == 128 * 528
    assert _replay(pipeline, sparse).useful_flops == 2 * 64 * 128 * 1024
    mixed = replace(sparse, spec=replace(sparse.spec, kv_dtype="mxfp4"))
    with pytest.raises(ValueError, match="flash_mla_fp4_requires_pinned_ub_allocation"):
        _program(pipeline, mixed)
    allocation = FlashMlaUbAllocation(259_264, frozenset({"--cce-disable-vf-stack-reserved-ubuf"}))
    mixed = replace(mixed, spec=replace(mixed.spec, flash_mla_ub=allocation))
    assert _kv_access(_program(pipeline, mixed)).logical_bytes == 64 * (528 + 288)
    with pytest.raises(LeafCapacityError, match="ub:259264>253952"):
        _replay(pipeline, mixed)
    hw = plan.hardware_env
    enlarged = replace(hw, microarch=replace(hw.microarch, ub_bytes=262_144))
    assert _replay(pipeline, mixed, hardware=enlarged).l_star_us > 0


def test_qfa_and_rope_first_packed_cache(pipeline):
    _, plan = pipeline
    layout = _op(plan, kv_layout="PACKED_LATENT", kv_dtype="fp8", fa_quant_mode="fp8")
    qfa = _op(plan, "paged_mla_qfa", kv_layout="C8_MXFP", kv_dtype="mxfp8", fa_quant_mode="mxfp8_qfa")
    if plan.hardware_env.soc_arch != "A5":
        with pytest.raises(ValueError, match="paged_mla_cache_precision_unsupported"):
            _program(pipeline, layout)
        with pytest.raises(ValueError, match="native_compute_mode_unsupported"):
            _program(pipeline, qfa)
        return
    assert _kv_access(_program(pipeline, layout)).logical_bytes == 64 * 608
    scale_ports = tuple(TensorPortContract(name, "ND", "fp32", (384,), (384,), 1536, 1536)
                        for name in ("value_scale", "value_scale_reciprocal"))
    qfa = replace(qfa, input_ports=scale_ports)
    program = _program(pipeline, qfa)
    assert program.total_work.aic_flops[0][0] == "mxfp8"
    assert _kv_access(program).logical_bytes == 64 * (576 + 512 + 2 * (9 + 8))
    assert program.tile_waves[0].phases[0].stages[0].hbm_accesses[0].logical_bytes == 8 * (576 + 18) + 3072
    assert _replay(pipeline, qfa).l_star_us > 0



def test_selected_physical_addresses_directional_hits_and_feature_binding(pipeline):
    _, plan = pipeline
    if plan.hardware_env.soc_arch != "A5":
        return
    op = _op(plan, "flash_mla::sparse_decode_fwd", variant="flash_mla", kv_dtype="fp8",
             paged=PagedAttentionParams(ori_bank_tokens=4, cmp_bank_tokens=1,
                                        selection_lists=((0, 528, 1056, -1, 4096),)))
    op = replace(op, abi_binding=replace(op.abi_binding, active_feature_flags=frozenset({"enable_prefix_caching"})))
    program = _program(pipeline, op)
    access = _kv_access(program)
    # The adjacent pair shares one 128 B sector. Both odd bank tails replay a row.
    assert access.logical_bytes == 6 * 528
    assert access.hit_bytes == 128 + 640 + 640
    assert access.aligned_bytes == access.hit_bytes + access.miss_bytes
    receipt = _replay(pipeline, op)
    assert receipt.l2_hit_bytes == access.hit_bytes
    assert receipt.active_feature_flags == frozenset({"enable_prefix_caching"})
    assert receipt.l_star_us <= receipt.duration_us
