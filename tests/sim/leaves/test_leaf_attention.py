# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Attention leaf physical accounting and source ABI regressions."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, ContextParallelParams
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp, ResolvedAbiCapability
from mindie_agent.sim.prediction.operators.attention import ATTENTION_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.attention.attention import _group_gqa_phase_views
from mindie_agent.sim.prediction.operators.attention.attention_decode import StagedGQADecode
from mindie_agent.sim.prediction.operators.attention.gqa_contracts import (
    _declare_ordinary_qk_norm_rope,
    _qkv_views,
)
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.prediction.rewrite_mhc_rules import qkv_norm_rope_fusion
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView


def _align(size, sector):
    return (size + sector - 1) // sector * sector


def _kernel(spec, implementation="fused_infer_attention_score", **options):
    abi = ResolvedAbiCapability(implementation, implementation, True, None, "aclnn", "caller", None)
    return replace(PhysicalKernelOp((0, 0, 0, "attention"), (), "attention", abi, (), (), spec,
                                    0, None, 0, "eager", (), ()), **options)


@pytest.fixture(scope="module")
def evaluator_inputs():
    case = compose_case("qwen3-32b", "A3", tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    return graph, plan, spine._physical[plan.physical_plan_sha256]


@pytest.mark.parametrize(("sku", "dtype"), [
    ("A2", "bf16"), ("A3", "fp16"), ("A3", "w8a8"),
    ("Ascend950DT_9582", "fp8_e4m3"), ("Ascend950DT_9582", "mxfp4"),
])
def test_evaluate_attention_roofline(evaluator_inputs, sku, dtype):
    hw = resolve_hardware_env(sku)
    graph, plan, execution = evaluator_inputs
    registry = DefaultLeafFamilyRegistry((ATTENTION_LEAF_DESCRIPTOR,))
    precision = "int8" if dtype == "w8a8" else dtype
    spec = AttentionKernelSpec(num_q_heads=4, num_kv_heads=2, head_dim=64, v_head_dim=32,
                               sequences=((1, 65),), query_dtype=dtype, kv_dtype=precision)
    op = _kernel(spec)
    if sku == "A3":
        group = HcclCommGroup("cp", (0, 1), "HCCS", fabric_tier="d2d_intra_node", effective_rank_peak_gbps=50)
        op = replace(op, hccl_group=group, declared_work=ResourceWorkTerms(hccl_bytes=512))
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),))

    def lower(kernel, env):
        return lower_leaf_program(registry.lookup(kernel).kernel.build_program(kernel, env), env)

    result = evaluate_plan(plan, graph, execution.case, execution.rewritten, "model",
                           primitives=None, primitive_table=None, registry=registry, lower=lower)
    receipt, = result.kernels
    work = receipt.issued_work
    assert work.aic_flops == ((precision, 2 * 4 * 65 * (64 + 32)),)
    sector = hw.microarch.l2_sector_bytes
    score, partial = 2 * 2 * 72 * 4, 2 * 2 * 32 * 4
    gm_workspace = not hw.microarch.has_l0c_to_ub
    fixpipe = _align(score, sector) + _align(partial, sector) if gm_workspace else score + partial
    assert work.fixpipe_bytes == fixpipe
    assert receipt.vector_ops == 5 * 4 * 65 + (4 + 3 * 32) * 4
    probability = 4 * 65 * (2 if precision in {"bf16", "fp16"} else 1)
    assert receipt.hbm_write_bytes == _align(4 * 32 * 2, sector) + (
        fixpipe + _align(probability, sector) if gm_workspace else 0
    )
    assert receipt.hbm_read_bytes == work.hbm_read_bytes > 0
    assert receipt.l2_hit_bytes == work.l2_bytes
    assert receipt.l_star_us <= receipt.duration_us
    assert result.summary.l_star_step_us <= result.summary.step_span_us
    assert receipt.mfu == pytest.approx(work.total_aic_flops / (
        hw.native_cube_peak_tflops(precision) * 1e6 * receipt.duration_us))
    assert receipt.vec_mfu == pytest.approx(work.vector_time_us(dict(hw.vector_peaks_tflops)) / receipt.duration_us)
    assert receipt.read_mbu == pytest.approx(receipt.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000 * receipt.duration_us))
    assert receipt.write_mbu == pytest.approx(receipt.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000 * receipt.duration_us))
    assert receipt.link_util == pytest.approx(512 / (50_000 * receipt.duration_us) if sku == "A3" else 0)
    assert isfinite(receipt.mbu)


def test_qfa_scales_and_single_token_mask():
    hw = resolve_hardware_env("Ascend950DT_9582")
    assert qfa_query_scale(20, 8, 2, 128, 20) == ("N2TGD", (2, 20, 4, 2, 2))
    assert qfa_query_scale(21, 8, 2, 128, 21) == ("TND", (21, 8, 2, 2))
    mask = TensorPortContract("attention_mask", "ND", "int8", (128, 128), (128, 128), 16384, 16384)
    for q, implement in ((1, "qfa_mxfp8_n2tgd"), (21, "qfa_mxfp8_tnd")):
        layout, shape = qfa_query_scale(q, 8, 2, 128, q)
        scale = TensorPortContract("query_scale", layout, "fp8_e8m0", shape, shape, q * 32, q * 32)
        spec = AttentionKernelSpec(phase="decode" if q == 1 else "prefill", query_tokens=q,
                                   sequences=((q, 513),), num_q_heads=8, num_kv_heads=2,
                                   kv_dtype="mxfp8", fa_quant_mode="mxfp8_qfa")
        leaf = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_kernel(spec, implement, input_ports=(mask, scale)), hw)
        by_id = {stage.stage_id: stage for stage in leaf.stages}
        assert by_id["query"].hbm_accesses[0].logical_bytes == q * (8 * 128 + 32)
        assert by_id["block_table"].hbm_accesses[0].logical_bytes == 8
        assert ("attention_mask" in by_id) is (q > 1)
        assert leaf.total_work.aic_flops[0][0] == "mxfp8"


def test_c8_gather_materializes_then_reads_dense_bf16():
    spec = AttentionKernelSpec(variant="gqa_c8_nz_gather", phase="prefill", query_tokens=32,
                               sequences=((32, 288),), num_q_heads=4, num_kv_heads=2,
                               head_dim=64, v_head_dim=64, kv_layout="PA_NZ", kv_dtype="int8", fa_quant_mode="int8_c8")
    leaf = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_kernel(spec, "gqa_int8_nz_gather_bf16_fia"),
                                                          resolve_hardware_env("A3"))
    stages = {stage.stage_id: stage for stage in leaf.stages}
    payload = 288 * 2 * (64 + 64)
    assert stages["gather_block_table"].hbm_accesses[0].logical_bytes == 3 * 4
    assert stages["gather_int8_nz"].work.hbm_read_bytes == 384 * 2 * (64 + 64)
    assert stages["dense_kv_materialize"].work.hbm_write_bytes == 2 * payload
    assert stages["dense_kv_read"].work.hbm_read_bytes == 2 * payload
    assert leaf.total_work.aic_flops[0][0] == "bf16"


def test_pcp_rank_lengths_and_noncausal_verify():
    cp = ContextParallelParams(pcp_degree=2, cp_mode="pcp_ring", pcp_rank_q_lens=(8,),
                               pcp_rank_kv_lens=(128,), global_seq_lens=(256,))
    spec = AttentionKernelSpec(phase="verify", query_tokens=8, sequences=((8, 128),),
                               cp=cp, causal=False, num_q_heads=4, num_kv_heads=2)
    leaf = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_kernel(spec), resolve_hardware_env("A3"))
    assert leaf.useful_flops == (("bf16", 2 * 8 * 128 * 4 * 256),)
    assert leaf.emitted_ports[0].logical_shape == (8, 4, 128)
    with pytest.raises(ValueError, match="attention_sequences_mismatch_pcp_rank_kv_lens"):
        replace(spec, sequences=((8, 256),))


def test_large_prefill_has_bounded_stage_count():
    spec = AttentionKernelSpec(phase="prefill", variant="gqa_prefill", batch_size=29,
                               query_tokens=29 * 23276, sequences=((23276, 23276),) * 29,
                               num_q_heads=32, num_kv_heads=8, kv_layout="TND")
    leaf = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_kernel(spec), resolve_hardware_env("A3"))
    assert 0 < len(leaf.stages) <= 64
    assert leaf.useful_flops == (("bf16", 29 * 23276 * 23277 * 32 * 256),)
    assert leaf.total_work.total_aic_flops > leaf.useful_flops[0][1]
    assert leaf.total_work.fixpipe_bytes > 0


def test_mixed_attention_groups_preserve_request_phase():
    views = (RequestView("prompt", 128, 0, True, "prefill"), RequestView("token", 1, 64, True, "decode"))
    groups = _group_gqa_phase_views(views, LayerPlan(0), ParallelSpec(), dp_width=1,
                                    cacheless=False, cohort_decode_views=(), split_fia_phases=True)
    assert [tuple(view.phase for _, view in entries) for _, _, _, entries in groups] == [("prefill",), ("decode",)]


def test_ordinary_text_norm_rope_rewrite_fuses_q_and_k():
    shape = (32, 8, 128)

    def node(name, family, deps=()):
        return OpSpec(name, family, "decode", 0, 0, (), shape, shape, shape, shape, deps=deps, dtype="bf16")

    qkv = node("qkv", "gemm")
    qnorm, knorm = (node(name, "rmsnorm", (qkv.op_id,)) for name in ("q_norm", "k_norm"))
    rope = node("rope", "rotary", (qnorm.op_id, knorm.op_id))
    ops = [qkv, qnorm, knorm, rope]
    _declare_ordinary_qk_norm_rope(ops, qkv, (qnorm.op_id, knorm.op_id), rope,
                                  _qkv_views(32, 8, 2, 128, False), "bf16")
    projection, fused = qkv_norm_rope_fusion(ops, "bf16")
    assert projection == qkv
    assert fused.deps == (qkv.op_id,)
    assert fused.returns == ("key",)
    assert fused.mte3_bytes == 32 * (8 + 2) * 128 * 2



def test_legacy_decode_uses_full_noncausal_context():
    shape = (8, 130, 4, 64)
    geometry = {"requests": ((8, 122),), "query_heads": 4, "kv_heads": 2, "head_dim": 64,
                "query_dtype": "bf16", "kv_dtype": "bf16", "causal": False}
    op = OpSpec("verify", "attention", "decode", 0, 0, (), shape, shape, shape, shape,
                dtype="bf16", metadata=(("gqa_decode", geometry),))
    recipe = StagedGQADecode(query_tile=4)
    spec = recipe.spec(op)
    assert {output.horizon for output in spec.outputs} == {130}
    assert recipe.work(op).matrix["bf16"] == 2 * 8 * 130 * 4 * 128


def test_l2_reuse_counts_physical_rereads():
    hw = resolve_hardware_env("Ascend950DT_9582")
    spec = AttentionKernelSpec(phase="prefill", query_tokens=256, sequences=((256, 256),),
                               head_dim=64, v_head_dim=64, kv_layout="TND")
    leaf = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_kernel(spec), hw)
    kv, = next(stage.hbm_accesses for stage in leaf.stages if stage.stage_id == "kv_payload_and_scales")
    assert (kv.logical_bytes, kv.hit_bytes, kv.miss_bytes) == (384 * 256, 128 * 256, 256 * 256)
    assert leaf.memory_delta.l2_hit_bytes == kv.hit_bytes
    assert leaf.memory_delta.l2_miss_bytes == leaf.memory_delta.hbm_read_bytes + leaf.memory_delta.hbm_write_bytes
