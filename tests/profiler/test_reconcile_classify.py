# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parity and boundary tests for the profiler reconciliation primitives."""

import ast
from dataclasses import replace
from importlib.util import resolve_name
from pathlib import Path

import pytest
from mindie_agent import profiler
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.reconciliation import ObservedKernelPMU, ObservedKernelRecord
from mindie_agent.core.trace_structure import StructureEvent, detect_structure
from mindie_agent.profiler.analyze.classify import classify_event
from mindie_agent.profiler.reconcile import classify
from mindie_agent.profiler.reconcile.classify import (
    DEFAULT_HCCL_SHADOW_TOLERANCE_NS,
    classify_observed_kernel_signature,
    classify_observed_pmu_bottleneck,
    hccl_wrapper_pairs,
    is_superkernel,
    union_ns,
    with_observed_signature,
)
from mindie_agent.profiler.reconcile.ingest import structure_event_for_kernel

pytestmark = pytest.mark.tier0


def test_classify_has_no_sim_imports():
    source = Path(classify.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), classify.__package__)
            imported.add(module)
            imported.update(f"{module}.{alias.name}" for alias in node.names)
    assert all(module != "mindie_agent.sim" and not module.startswith("mindie_agent.sim.") for module in imported)


def test_profiler_exports_classifiers():
    assert profiler.classify_observed_kernel_signature is classify_observed_kernel_signature
    assert profiler.classify_observed_pmu_bottleneck is classify_observed_pmu_bottleneck


@pytest.mark.parametrize(
    ("name", "kernel_type", "expected"),
    [
        ("AivKernel", "hcom_allReduce__0", ("collective", "allreduce")),
        ("HcclAllGather", "COMMUNICATION", ("collective", "allgather")),
        ("aclnnReduceScatter", "COMMUNICATION", ("collective", "reducescatter")),
        ("hcom_alltoallv__0", "COMMUNICATION", ("collective", "alltoallv")),
        ("hcom_alltoall__0", "COMMUNICATION", ("collective", "alltoall")),
        ("HcclBroadcast", "COMMUNICATION", ("collective", "broadcast")),
        ("hcom_send__0", "COMMUNICATION", ("collective", "pp_p2p")),
        ("hcom_receive__0", "COMMUNICATION", ("collective", "pp_p2p")),
        ("MatmulAllReduce", "MatMulV3", ("collective", "matmul_allreduce")),
        ("aclnnMatmulReduceScatter", "MatMulV3", ("collective", "matmul_reducescatter")),
        ("aclnnAllGatherMatmul", "MatMulV3", ("collective", "allgather_matmul")),
        ("aclnnMoeDistributeDispatchV2", "AI_CORE", ("moe_transport", "mc2_dispatch")),
        ("aclnnMoeDistributeCombine", "AI_CORE", ("moe_transport", "mc2_combine")),
        ("mc2_dispatch", "AI_CORE", ("moe_transport", "mc2_dispatch")),
        ("mc2_combine", "AI_CORE", ("moe_transport", "mc2_combine")),
        ("MoeInitRoutingV2", "AI_CORE", ("moe_routing", None)),
        ("aclnnMoeTokenUnpermute", "AI_CORE", ("moe_routing", None)),
        ("TopkSoftmax", "AI_CORE", ("moe_routing", None)),
        ("_ZN9deep_gemm14bf16_gemm_impl_GemmTypeE0E", "AI_CORE", ("matrix", None)),
        ("_ZN9deep_gemm13fp8_gemm_impl_GemmTypeE1E", "AI_CORE", ("grouped_gemm", None)),
        ("aclnnGroupedMatmulV3", "AI_CORE", ("grouped_gemm", None)),
        ("hcom_aicpu_schedule", "HCCL_AICPU_Sched", ("hccl_aicpu_schedule", None)),
        ("hcom_allReduce_AicpuKernel_503_0_1", "AI_CPU", ("collective", "allreduce")),
        ("MemcpyAsync", "SDMA", ("sdma", None)),
        ("aclnnUnknown_MatMulV3_0_RmsNorm", "AI_CORE", ("norm", None)),
        ("aclnnMatmul_MatMulV3_0_MatMul", "AI_CORE", ("matrix", None)),
        ("aclnnFusedInferAttentionScoreV2", "AI_CORE", ("attention", None)),
        ("SparseFlashMla", "AI_CORE", ("mla", None)),
        ("SparseFlashMlaVllm", "AI_CORE", ("mla", None)),
        ("aclnnMlaPrologV2", "AI_CORE", ("mla_prolog", None)),
        ("MixedQuantSparseFlashMla", "AI_CORE", ("paged_mla", None)),
        ("MqsMlaMetadataKernel", "AI_CORE", ("mqsmla", None)),
        ("QuantSparseLightningIndexer", "AI_CORE", ("sparse_indexer", None)),
        ("DecodeQkScoreKernel", "AI_CORE", ("sparse_indexer", None)),
        ("ChunkKda", "AI_CORE", ("kda", None)),
        ("FusedRecurrentGatedDeltaRule", "AI_CORE", ("gdn", None)),
        ("ChunkLocalCumsumVectorKernel", "AI_CORE", ("linear_attention", None)),
        ("CausalConv1d", "AI_CORE", ("causal_conv", None)),
        ("aclnnDequantSwigluQuant", "AI_CORE", ("quant", None)),
        ("RotaryPositionEmbedding", "AI_CORE", ("rotary", None)),
        ("aclnnAddRmsNorm", "AI_CORE", ("norm", None)),
        ("GatherV3", "AI_CORE", ("embedding", None)),
        ("Multinomial", "AI_CORE", ("sampling", None)),
        ("ScalarIncrementKernel", "AI_CORE", ("elementwise", None)),
        ("epbuffer.dispatch", "", ("moe_transport", None)),
        ("engramBuffer.fetch", "", ("cache_transfer", None)),
        ("engramBuffer.write", "", ("cache_store", None)),
        ("_C_ascend.dispatch_ffn_combine", "", ("moe_transport", None)),
        ("hyper_connections.hc_sinkhorn", "", ("elementwise", None)),
        ("opaque", "  Cache_Transfer  ", ("cache_transfer", None)),
        ("mm_v2", "AI_CORE", ("matrix", None)),
        ("AddV3", "AI_CORE", ("elementwise", None)),
        ("index_2", "AI_CORE", ("embedding", None)),
        ("sendMetrics", "AI_CORE", ("unknown", None)),
        ("opaque", "", ("unknown", None)),
    ],
)
def test_observed_kernel_signature_parity(name, kernel_type, expected):
    assert classify_observed_kernel_signature(name, kernel_type) == expected


def test_sparse_flash_mla_vllm_uses_the_original_attention_abi():
    alias = "SparseFlashMlaVllm"
    assert DEFAULT_ABI_REGISTRY.resolve(name=alias) is DEFAULT_ABI_REGISTRY.get("SparseFlashMla")
    assert classify_event(name=alias) == classify_event(name="SparseFlashMla")
    row = ObservedKernelRecord(alias, alias, "MIX_AIC", 0, 1.0)
    assert structure_event_for_kernel(0, row).role == "attention"


def test_kda_subops_share_one_markerless_layer():
    names = ("FusedKdaGating", "FusedRecurrentKda", "aclnnChunkKdaFwdV2", "ChunkKdaFwdFinalize")
    mixers = [
        structure_event_for_kernel(
            index, ObservedKernelRecord(name, "AI_VECTOR_CORE", "AI_VECTOR_CORE", index, 0.001, device_id=0),
        )
        for index, name in enumerate(names, 1)
    ]
    assert [event.role for event in mixers] == ["auxiliary", "kda", "kda", "kda"]
    result = detect_structure([
        StructureEvent(0, 0, 1, "Embedding", "embedding", device_id="0", output_width=4096, vocab_width=32000),
        *mixers,
        StructureEvent(5, 5, 6, "SwiGlu", "ffn", device_id="0"),
        StructureEvent(6, 6, 7, "MatMul", "matrix", device_id="0",
                       input_width=4096, output_width=32000, weight=(4096, 32000)),
    ])
    assert result.layer_count == result.complete_forward_count == 1


@pytest.mark.parametrize(
    ("counter", "core", "pipe", "bound"),
    [
        (" MAC_RATIO ", "AIC", "aic_mac", "aic"),
        ("mte1_ratio", "AIC", "aic_mte1", "aic"),
        ("mte2_ratio", "AIC", "aic_mte2", "hbm"),
        ("fixpipe_ratio", "AIC", "aic_fixpipe", "fixpipe"),
        ("vec_ratio", "AIV", "aiv_vec", "aiv"),
        ("mte2_ratio", "AIV", "aiv_mte2", "hbm"),
        ("mte3_ratio", "AIV", "aiv_mte3", "hbm"),
        ("scalar_ratio", "AIV", "aiv_scalar", "aiv"),
    ],
)
def test_pmu_pipe_aliases(counter, core, pipe, bound):
    row = ObservedKernelRecord("MatMul", "MatMul", core, 0, 10.0, pmu=ObservedKernelPMU(counters=((counter, "0.7"),)))
    assert classify_observed_pmu_bottleneck(row) == (pipe, bound)


def test_pmu_distinguishes_mixed_vector_mte2_and_prefers_qualified_ratios():
    pmu = ObservedKernelPMU(counters=(("mte2_ratio", "0.9"),), raw_core_type="MIX_AIV")
    row = ObservedKernelRecord("mixed", "mixed", "MIX", 0, 10.0, pmu=pmu)
    assert classify_observed_pmu_bottleneck(row) == ("aiv_mte2", "hbm")
    assert classify_observed_pmu_bottleneck(replace(row, core_type="AIC", pmu=replace(pmu, raw_core_type="MIX_AIC"))) == (
        "aic_mte2", "hbm",
    )
    qualified = replace(pmu, counters=(*pmu.counters, ("aiv_mte2_ratio", "0.2"), ("aic_mte2_ratio", "0.3")))
    assert classify_observed_pmu_bottleneck(replace(row, pmu=qualified)) == ("aic_mte2", "hbm")


def test_pmu_uses_max_duplicate_and_pipe_order_for_ties():
    counters = (("vec_ratio", "0.8"), ("mac_ratio", "0.8"), ("mac_ratio", "0.3"))
    row = ObservedKernelRecord("mixed", "mixed", "MIX", 0, 10.0, pmu=ObservedKernelPMU(counters=counters))
    assert classify_observed_pmu_bottleneck(row) == ("aic_mac", "aic")


@pytest.mark.parametrize(
    ("duration_us", "ratio", "expected"),
    [
        (5.9, "0.10", ("launch_or_prologue", "launch")),
        (6.0, "0.149", ("launch_or_prologue", "launch")),
        (6.001, "0.149", ("low_util_or_sync", "launch")),
        (6.0, "0.15", ("aic_mac", "aic")),
    ],
)
def test_pmu_thresholds(duration_us, ratio, expected):
    pmu = ObservedKernelPMU(counters=(("mac_ratio", ratio),))
    row = ObservedKernelRecord("MatMul", "MatMul", "AIC", 0, duration_us, pmu=pmu)
    assert classify_observed_pmu_bottleneck(row) == expected


@pytest.mark.parametrize(
    ("core", "kind", "expected"),
    [
        ("AIC", None, (None, None)),
        ("HCCL", None, ("comm_or_aicpu", "link")),
        ("AICPU", None, ("comm_or_aicpu", "aicpu")),
        ("AICPU", "allreduce", ("comm_or_aicpu", "link")),
    ],
)
def test_pmu_classifies_transport_or_aicpu_without_counters(core, kind, expected):
    row = ObservedKernelRecord("kernel", "kernel", core, 0, 10.0, collective_kind=kind)
    assert classify_observed_pmu_bottleneck(row) == expected


@pytest.mark.parametrize("raw", ["nan", "+Inf", "-Infinity", "1e999", "bad", "", "0.3%", "0__1", "\x1c0.5", "-0.4"])
def test_pmu_ignores_invalid_ratios(raw):
    pmu = ObservedKernelPMU(counters=(("mac_ratio", raw), ("unrecognized_ratio", "0.8")))
    row = ObservedKernelRecord("MatMul", "MatMul", "AIC", 0, 10.0, pmu=pmu)
    assert classify_observed_pmu_bottleneck(row) == (None, None)


@pytest.mark.parametrize("raw", [" \t+.5E+0\n", "0.5_0", "\u00a0.٥\u2003"])
def test_pmu_accepts_finite_float_syntax(raw):
    pmu = ObservedKernelPMU(counters=(("mac_ratio", raw),))
    row = ObservedKernelRecord("MatMul", "MatMul", "AIC", 0, 10.0, pmu=pmu)
    assert classify_observed_pmu_bottleneck(row) == ("aic_mac", "aic")


def test_with_observed_signature_fills_missing_identity_and_reuses_complete_row():
    row = ObservedKernelRecord("AivKernel", "hcom_allReduce__0", "AIV", 0, 10.0, wire_bytes=256)
    classified = with_observed_signature(row)
    assert classified == replace(row, family="collective", collective_kind="allreduce", core_type="HCCL")
    assert with_observed_signature(classified) is classified


def test_with_observed_signature_preserves_recorded_family_and_kind():
    row = ObservedKernelRecord(
        "AivKernel", "hcom_allReduce__0", "AIV", 0, 10.0, family="custom", collective_kind="allgather",
    )
    assert with_observed_signature(row) == replace(row, core_type="HCCL")


def test_with_observed_signature_special_cases():
    schedule = ObservedKernelRecord(
        "hcom_aicpu_schedule", "HCCL_AICPU_Sched", "HCCL", 0, 10.0,
        family="collective", collective_kind="allreduce",
    )
    assert with_observed_signature(schedule) == replace(
        schedule, family="hccl_aicpu_schedule", collective_kind=None, core_type="AICPU",
    )
    sdma = ObservedKernelRecord("MemcpyAsync", "SDMA", None, 0, 10.0, family="unknown")
    assert with_observed_signature(sdma) == replace(sdma, family="sdma")


@pytest.mark.parametrize(
    ("name", "kernel_type", "expected"),
    [
        ("SK_001", "AI_CORE", True),
        ("opaque", "FusedSuperKernelV2", True),
        ("superkernel_as_name_only", "AI_CORE", False),
        ("prefix_sk_001", "AI_CORE", False),
    ],
)
def test_is_superkernel(name, kernel_type, expected):
    assert is_superkernel(ObservedKernelRecord(name, kernel_type, None, 0, 1.0)) is expected


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        ([], 0),
        ([(5, 2), (-2, -2)], 0),
        ([(7, 9), (1, 4), (3, 7), (1, 4), (2, 3), (12, 15), (20, 10)], 11),
        ([(10, 15), (-5, -8), (-4, 0), (7, 5)], 9),
    ],
)
def test_union_ns(intervals, expected):
    assert union_ns(intervals) == expected


@pytest.fixture
def hccl_pair():
    wrapper = ObservedKernelRecord(
        "hcom_allReduce__0", "HcclAllReduce", "HCCL", 1000, 1.0, collective_kind="allreduce",
        capture_window_id="step4", device_id=2, parent_edge_id="edge", stream_id=7, duration_ns=1000,
    )
    child = replace(wrapper, name="AivKernel", kernel_type="hcom_allReduce__0", core_type="AIV")
    return wrapper, child


def test_hccl_wrapper_pairs_strict_identity(hccl_pair):
    wrapper, child = hccl_pair
    unrelated = [
        replace(child, capture_window_id="step5"),
        replace(child, device_id=3),
        replace(child, parent_edge_id="other"),
        replace(child, collective_kind="allgather"),
        replace(child, stream_id=8),
        replace(child, kernel_type="MatMul"),
        replace(child, collective_kind=None),
        replace(child, duration_ns=999),
    ]
    assert hccl_wrapper_pairs([child, *unrelated, wrapper], endpoint_tolerance_ns=0) == ({9: 0}, set())
    assert hccl_wrapper_pairs([replace(wrapper, stream_id=-1), replace(child, stream_id=8)]) == ({0: 1}, set())


def test_hccl_wrapper_pairs_endpoint_tolerance(hccl_pair):
    wrapper, child = hccl_pair
    wrapper = replace(wrapper, collective_kind=None)
    child = replace(child, start_ns=1500, stream_id=8, collective_kind=None)
    assert hccl_wrapper_pairs((wrapper, child), endpoint_tolerance_ns=0) == ({}, set())
    assert hccl_wrapper_pairs((wrapper, child)) == ({0: 1}, set())
    tolerance = DEFAULT_HCCL_SHADOW_TOLERANCE_NS
    assert hccl_wrapper_pairs((wrapper, child), endpoint_tolerance_ns=tolerance) == ({0: 1}, set())
    assert hccl_wrapper_pairs(
        (wrapper, replace(child, duration_ns=1001)), endpoint_tolerance_ns=tolerance,
    ) == ({}, set())
    assert hccl_wrapper_pairs(
        (wrapper, replace(child, start_ns=1501, duration_ns=999)), endpoint_tolerance_ns=tolerance,
    ) == ({}, set())


def test_hccl_wrapper_pairs_rejects_ambiguous_matches(hccl_pair):
    wrapper, child = hccl_pair
    assert hccl_wrapper_pairs((wrapper, child, replace(child, task_id=5))) == ({}, {0})
    assert hccl_wrapper_pairs((wrapper, child, replace(wrapper, task_id=5))) == ({}, {0, 2})
