# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed MLA replay, chunked history and feature accounting."""

from dataclasses import replace
from math import isfinite
from types import SimpleNamespace

import pytest
from mindie_agent.sim import target_operators
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, ContextParallelParams, MlaParams
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.operators.mla import MLA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla.mla_epilogs import _fold_index_cache
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.step import StepRequest


def _op(spec, *, flags=(), group=None, comm=0, workspace=0):
    abi = ResolvedAbiCapability(spec.variant, "aclnnFusedInferAttentionScore", True, None, "aclnn",
                                "auto_default", None, active_feature_flags=frozenset(flags))
    return PhysicalKernelOp((0, 0, 0, "typed_mla"), (), "mla", abi, (), (), spec, workspace,
                            group, 0, "eager", (), (), declared_work=ResourceWorkTerms(hccl_bytes=comm))


@pytest.fixture(scope="module")
def replay():
    registry = DefaultLeafFamilyRegistry((MLA_DESCRIPTOR,))
    case = compose_case("qwen3-32b", "A3", tp=1, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    execution = spine._physical[plan.physical_plan_sha256]

    def evaluate(op, sku="Ascend910_9362"):
        hw = resolve_hardware_env(sku)
        typed_plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),))
        table = load_primitives(hw.canonical_sku)
        result = evaluate_plan(typed_plan, graph, execution.case, execution.rewritten, "model",
                               primitives=table, primitive_table=table, registry=registry, lower=spine.lower_kernel)
        receipt, = result.kernels
        assert receipt.traffic_basis == "executed_leaf"
        assert receipt.l_star_us <= receipt.duration_us
        assert all(isfinite(value) and 0 <= value <= 1 for value in (
            receipt.mfu, receipt.vec_mfu, receipt.mbu, receipt.read_mbu, receipt.write_mbu, receipt.link_util,
        ))
        return receipt, spine.lower_kernel(op, hw).source

    return evaluate


def test_h1_1_04_dense_prefill_has_separate_paged_history_fia_and_lse_merge(replay):
    spec = AttentionKernelSpec(variant="mla_prefill", phase="prefill", query_tokens=128, num_q_heads=8,
                               sequences=((128, 4224),), return_lse=True,
                               mla=MlaParams(512, absorbed=False, chunked_history_load=True, lse_merge_enabled=True))
    receipt, program = replay(_op(spec))
    setup, current, gather, projection, history, merge = program.stages
    assert setup.stage_id == "fixpipe_setup"
    assert tuple(stage.stage_id.split("_")[0] for stage in program.stages[1:]) == (
        "attention", "history", "kv", "attention", "merge",
    )
    assert gather.hbm_accesses[0].logical_bytes == 4_718_592 + 32 * 4
    assert projection.work.aic_flops == (("bf16", 2 * 4096 * 8 * 256 * 512),)
    assert current.work.total_aic_flops == 2 * (128 * 129 // 2) * 8 * (192 + 128)
    assert history.work.total_aic_flops == 2 * 128 * 4096 * 8 * (192 + 128)
    assert merge.hbm_accesses[0].logical_bytes == 2 * (128 * 8 * 128 * 2 + 4096)
    assert receipt.issued_work.fixpipe_bytes == sum(stage.work.fixpipe_bytes for stage in program.stages) > 0
    assert receipt.hbm_read_bytes == program.memory_delta.hbm_read_bytes
    assert receipt.hbm_write_bytes == program.memory_delta.hbm_write_bytes
    assert receipt.l2_hit_bytes == program.memory_delta.l2_hit_bytes
    _, chunked = replay(_op(spec, workspace=1024 * 1152))
    assert sum(s.stage_id.startswith("history_gather_") for s in chunked.stages) == 4


@pytest.mark.parametrize(("sku", "query_dtype", "kv_dtype", "precision"), (
    ("A2", "bf16", "bf16", "bf16"),
    ("Ascend910_9362", "fp16", "fp16", "fp16"),
    ("Ascend910_9362", "w8a8", "int8", "int8"),
    ("Ascend910_9362", "bf16", "fp8", "bf16"),
    ("Ascend950DT_9582", "fp8", "fp8", "fp8_e4m3"),
    ("Ascend950DT_9582", "mxfp4", "mxfp4", "mxfp4"),
))
def test_ff18_typed_inputs_define_native_precision_and_directional_work(replay, sku, query_dtype, kv_dtype, precision):
    spec = AttentionKernelSpec(variant="mla_decode", query_tokens=2, num_q_heads=8, sequences=((2, 129),),
                               query_dtype=query_dtype, kv_dtype=kv_dtype, mla=MlaParams(512))
    receipt, program = replay(_op(spec), sku)
    flops = 2 * (128 + 129) * 8 * (576 + 512)
    assert program.total_work.aic_flops == ((precision, flops),)
    assert receipt.issued_work.fixpipe_bytes == 4 * (257 * 8 + 2 * 8 * 512)
    assert receipt.hbm_write_bytes == 2 * 8 * 512 * 2
    hw = resolve_hardware_env(sku)
    assert receipt.mfu == pytest.approx(flops / (hw.native_cube_peak_tflops(precision) * 1e6 * receipt.duration_us))
    assert receipt.read_mbu == pytest.approx(receipt.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000 * receipt.duration_us))
    assert receipt.write_mbu == pytest.approx(receipt.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000 * receipt.duration_us))


@pytest.mark.parametrize(("feature", "phase", "cp", "stage", "wire"), (
    ("dsv41_pcp_c2_ring_gather", "prefill", ContextParallelParams(pcp_degree=2, cp_mode="pcp_ring"),
     "pcp_c2_ring_gather", 4096),
    ("universal_dcp_query_gather", "decode", ContextParallelParams(dcp_degree=2, cp_mode="dcp_gather"),
     "dcp_query_gather", 8 * 576 * 2),
))
def test_pure_008_excluded_context_parallel_feature_removes_traffic(replay, feature, phase, cp, stage, wire):
    spec = AttentionKernelSpec(variant=f"mla_{phase}", phase=phase, num_q_heads=8, sequences=((1, 128),),
                               mla=MlaParams(512), cp=cp)
    group = HcclCommGroup("cp", (0, 1), "HCCS", fabric_tier="d2d_intra_node", effective_rank_peak_gbps=100)
    enabled, program = replay(_op(spec, flags=(feature,), group=group, comm=wire))
    disabled, off = replay(_op(spec, group=group))
    assert stage in {entry.stage_id for entry in program.stages}
    assert enabled.link_bytes == wire and enabled.fabric_tier == "d2d_intra_node"
    assert enabled.link_util == pytest.approx(wire / (100_000 * enabled.duration_us))
    assert disabled.link_bytes == disabled.link_util == 0
    assert all(entry.stage_id != stage for entry in off.stages)


def test_h1_1_05_folded_index_cache_accounts_for_records_and_slot_reads():
    builder = Builder("candidate_source", SimpleNamespace(index=20), 0, (), None, "prefill")
    folded = _fold_index_cache(builder, "candidate_source.index_store", 128)
    op, = builder.ops
    assert op.op_id == folded
    assert op.deps == ("candidate_source.index_store",)
    assert op.local_shape == (16, 1, 544)
    assert op.mte2_bytes == 9728
    assert op.mte3_bytes == 8704


def test_h1_1_05_candidate_filter_consumes_folded_storage_and_candidate_lengths():
    case = compose_case("deepseek-v4.1-flash", "Ascend950DT_9582", tp=1, layers=25, prompt_tokens=128, output_tokens=2)
    ops = target_operators(case, phase="prefill", tokens=128, context=4096, scope="body")
    folded = next(op for op in ops if op.layer == 20 and op.recipe == "index_cache_fold")
    candidates = next(op for op in ops if op.layer == 20 and op.recipe == "candidate_blocks")
    selector = next(op for op in ops if op.layer == 24 and op.recipe == "index_quant_sparse_lightning")
    assert folded.mte3_bytes == 8704
    assert set((folded.op_id, candidates.op_id)) <= set(selector.deps)
    assert "candidate_lengths" in candidates.returns
    assert dict(selector.metadata)["native_kind"] == "aclnnQuantSparseLightningIndexer"
