# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace
from math import isfinite
from types import SimpleNamespace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import CacheCommitKernelSpec, SparseIndexerKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.leaf_linkage import CacheTransferContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.prediction.operators.sparse_indexer import SPARSE_INDEXER_LEAF
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module", params=["a2", "Ascend910_9382", "a5"])
def step(request):
    case = compose_case("deepseek-v3.2", hardware=request.param, layers=1)
    registry = DefaultLeafFamilyRegistry((SPARSE_INDEXER_LEAF,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request_spec = StepRequest("decode", context=128, scope="body")
    env = spine.resolve_environment(request_spec)
    graph = spine.build_logical_graph(request_spec, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    source = next(op for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "sparse_indexer")
    compiled = spine._physical[plan.physical_plan_sha256]
    return spine, graph, plan, source, compiled


def _evaluate(step, spec, *, implementation=None, flags=(), inputs=(), group=None, wire=0, hw=None):
    spine, graph, plan, source, compiled = step
    abi = replace(source.abi_binding, implementation_id=implementation or source.abi_binding.implementation_id,
                  active_feature_flags=frozenset(flags))
    kernel = replace(source, abi_binding=abi, spec=spec, input_ports=inputs, data_deps=(), control_deps=(),
                     stream_overlap=None, hccl_group=group, declared_work=ResourceWorkTerms(hccl_bytes=wire))
    hw = hw or plan.hardware_env
    isolated = replace(plan, hardware_env=hw, kernels_by_rank=((source.occurrence_key[2], (kernel,)),))
    rewritten = SimpleNamespace(request_views=compiled.rewritten.request_views, executable=())
    evaluated = evaluate_plan(isolated, graph, compiled.case, rewritten, "body", primitives=spine.primitives,
                              primitive_table=spine.primitive_table, registry=spine.leaf_registry,
                              lower=spine.lower_kernel)
    (receipt,) = evaluated.kernels
    program = spine.lower_kernel(kernel, hw).source
    assert receipt.traffic_basis == "executed_leaf"
    assert 0 <= receipt.l_star_us <= receipt.duration_us
    assert 0 <= evaluated.summary.l_star_step_us <= evaluated.summary.step_span_us
    return receipt, program


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "w8a8", "fp8", "mxfp4"])
def test_scoring_conserves_issued_and_useful_work(step, dtype):
    hw = step[2].hardware_env
    spec = SparseIndexerKernelSpec(query_tokens=3, scanned_rows=8, index_heads=16, index_dim=128,
                                  compress_ratio=2, request_spans=((3, 16),), query_dtype=dtype,
                                  cache_dtype=dtype, head_weight_dtype="bf16")
    if dtype in {"fp8", "mxfp4"} and hw.soc_arch != "A5":
        with pytest.raises(ValueError, match="native_compute_mode_unsupported"):
            _evaluate(step, spec)
        return
    row, program = _evaluate(step, spec)
    pairs = 7 + 7 + 8
    assert row.useful_flops == 2 * pairs * 16 * 128
    assert program.total_work.total_aic_flops == 2 * 3 * 16 * 16 * 128
    assert program.total_work.fixpipe_bytes == pairs * 16 * 4
    assert row.vector_ops == pairs * (16 * 3 - 1)
    assert row.hbm_write_bytes == pairs * 4 + (0 if hw.microarch.has_l0c_to_ub else pairs * 16 * 4)
    assert row.link_bytes == program.total_work.hccl_bytes == 0
    assert row.mfu == pytest.approx(row.useful_flops /
                                    (hw.native_cube_peak_tflops(program.total_work.aic_flops[0][0]) * 1e6 * row.duration_us))
    assert row.read_mbu == pytest.approx(row.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000 * row.duration_us))
    assert row.write_mbu == pytest.approx(row.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000 * row.duration_us))
    assert all(isfinite(value) and 0 <= value <= 1 for value in (row.mfu, row.vec_mfu, row.mbu, row.link_util))


def test_compiled_indexer_uses_registered_leaf_in_mixed_replay(step):
    spine, _, plan, source, _ = step
    receipt = spine.evaluate(plan, "body")
    row = next(row for row in receipt.kernels if row.occurrence_key == source.occurrence_key)
    assert row.traffic_basis == "executed_leaf"
    assert row.issued_work.fixpipe_bytes > 0
    assert 0 < row.l_star_us <= row.duration_us


def test_online_topk_avoids_materializing_the_score_row(step):
    spec = SparseIndexerKernelSpec(query_tokens=2, scanned_rows=32, index_heads=16, index_dim=128, causal=False,
                                  query_dtype="bf16", cache_dtype="bf16", topk_items=4,
                                  fused_topk=True, return_values=True)
    baseline, _ = _evaluate(step, spec)
    online, program = _evaluate(step, spec, flags=("indexer_online_ub_topk",))
    assert baseline.hbm_read_bytes - online.hbm_read_bytes == 2 * 32 * 4
    assert baseline.hbm_write_bytes - online.hbm_write_bytes == 2 * 32 * 4
    assert baseline.compute_ops == online.compute_ops
    assert program.stages[-1].hbm_accesses[0].logical_bytes == 2 * 4 * (4 + 4)


def test_dcp_rank_local_extent_and_l2_reuse(step):
    spec = SparseIndexerKernelSpec(batch_size=2, query_tokens=2, scanned_rows=128, request_spans=((1, 128), (1, 128)),
                                  index_heads=16, index_dim=128, query_dtype="bf16", cache_dtype="bf16",
                                  shared_prefix=True)
    hw = step[2].hardware_env
    l2_rate = hw.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s", stat="certified_upper_capacity")
    hw = replace(hw, microarch=replace(hw.microarch, pipe_rates_per_s=(*hw.microarch.pipe_rates_per_s,
                                                                      ("l2", l2_rate))))
    whole, _ = _evaluate(step, spec, hw=hw)
    shard, program = _evaluate(step, replace(spec, scanned_rows=64), flags=("sfa_dcp_sharded_indexer",), hw=hw)
    assert shard.compute_ops * 2 == whole.compute_ops
    assert whole.l2_hit_bytes == 128 * 128 * 2
    assert shard.l2_hit_bytes == shard.link_bytes == 0
    assert program.memory_delta.l2_miss_bytes == shard.hbm_read_bytes + shard.hbm_write_bytes


def test_h2_05_remap_uses_vector_sort_and_preserves_index_payload_width(step):
    spec = VectorNormKernelSpec(rows=2, width=32, input_dtype="int32", output_dtype="int32")
    row, program = _evaluate(step, spec, implementation="_remap_sort")
    assert row.compute_ops == program.total_work.fixpipe_bytes == row.link_bytes == 0
    assert row.vector_ops == 2 * (32 * 10 + 32 * 5 * 6 // 4)
    assert row.hbm_read_bytes == row.hbm_write_bytes == 2 * 32 * 4


def test_csa2_fusion_elides_the_ub_resident_port_read(step):
    spec = CacheCommitKernelSpec(variant="index_cache_writer", state_plane="index_k", tokens=2,
                                 row_bytes=128, scale_bytes_per_token=2)
    index = TensorPortContract("key", "ND", "int8", (2, 128), (2, 128), 256, 256, scale_bytes=4,
                               onchip_ub_resident=True)
    base, _ = _evaluate(step, spec, implementation="index_cache_writer_composite", inputs=(index,))
    fused, _ = _evaluate(step, spec, implementation="index_cache_writer_composite", inputs=(index,),
                         flags=("csa2_indexer_epilogue_fusion",))
    assert base.hbm_read_bytes == base.hbm_write_bytes == fused.hbm_write_bytes == 260
    assert fused.hbm_read_bytes == 0


def test_dcp_cache_transfer_accounts_for_wire_and_link_utilization(step):
    hw = step[2].hardware_env
    tier = hw.fabric.tier("d2d_intra_node")
    peak = tier.aggregate_physical_peak_gbps(2)
    group = HcclCommGroup("dcp:0,1", (0, 1), "HCCS", fabric_tier=tier.tier,
                          effective_rank_peak_gbps=peak)
    transfer = CacheTransferContract("index", "index_k", "peer_rdma", "bf16", "bf16", "ND", "ND",
                                     (0,), (1,), ((0, 4096),), 4096, 128, 8192, "HCCS")
    spec = CacheCommitKernelSpec(variant="sparse_kv_offload", state_plane="index_k", transfer=transfer)
    row, _ = _evaluate(step, spec, implementation="sparse_kv_offload_composite", group=group, wire=transfer.wire_bytes)
    assert row.hbm_read_bytes == row.link_bytes == 8192
    assert row.hbm_write_bytes == 0
    assert row.link_util == pytest.approx(row.link_bytes / (peak * 1000 * row.duration_us))


@pytest.mark.parametrize("feature", ["keypool_int8_indexer", "kv_quant_sfa_scale_precompute", "msa_index_score_v2_topk"])
def test_retired_features_cannot_claim_a_leaf(feature):
    registry = DefaultLeafFamilyRegistry((SPARSE_INDEXER_LEAF,))
    assert registry.feature_owner(feature) is None
