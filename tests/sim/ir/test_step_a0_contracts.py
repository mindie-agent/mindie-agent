# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 contracts for the typed Sim origin and its producer boundaries."""

from contextlib import closing
from csv import DictReader
from dataclasses import FrozenInstanceError, asdict, replace
from inspect import signature
from math import inf, nan
from pathlib import Path
from typing import get_args, get_type_hints

import pytest
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.sim import runtime_advisor
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import (
    CANONICAL_ATTENTION_KINDS,
    COMPOSITE_PLACEHOLDER_SUFFIX,
    DieMicroarchSpec,
    EvaluatedKernelReceipt,
    MemoryCapacityReceipt,
    MoeTransportBindingContract,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PipeCapTerm,
    ResolvedAbiCapability,
    RoleMemoryCapacityReceipt,
    StepEvaluator,
    TypedAttentionGraphBuilder,
    VectorNormKernelSpec,
    assert_non_composite_implementation_id,
    role_memory_capacity_receipts,
    validate_executable_abi,
)
from mindie_agent.sim.ir.bindings import PipeRateEntry, PipeRateScopeEntry, ResourceKey
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.runtime import accel_build
from mindie_agent.sim.reconciliation.contracts import (
    OBSERVED_KERNEL_FAMILIES,
    CounterfactualDeltaVerdict,
    FiveBucketShareParity,
    Law5BenchmarkVerdict,
    Law5TolerancePolicy,
    ObservedKernel,
    TopologyRankVerdict,
    classify_observed_kernel_signature,
)

pytestmark = pytest.mark.tier0
_PROFILER_FIXTURES = Path(__file__).resolve().parents[2] / "profiler" / "fixtures"


@pytest.fixture
def abi():
    return ResolvedAbiCapability("rms_norm", "aclnnRmsNorm", True, Slot(), "aclnn", "auto_default", Slot())


def test_executable_admission_requires_a_witness_on_canonical_bindings(abi):
    assert COMPOSITE_PLACEHOLDER_SUFFIX == "_composite"
    assert assert_non_composite_implementation_id(abi.implementation_id) == abi.implementation_id
    op = PhysicalKernelOp((0, 0, 0, "norm"), ("norm",), "norm", abi, (), (),
                          VectorNormKernelSpec(), 0, Slot.empty(), 0, "eager", (), ())
    assert op.validate_executable_abi() is abi
    hw = resolve_hardware_env("Ascend910_9382", mode="disabled")
    plan = PhysicalKernelPlan("graph", hw, "stack", "rewrite", ((0, (op,)),), (), ())
    with pytest.raises(ValueError, match="physical_plan_missing_admission_witness"):
        plan.validate_executable_abis()
    for invalid, reason in (
        (replace(abi, implementation_id="norm_COMPOSITE"), "composite_implementation_id"),
        (replace(abi, implementation_id="analytical"), "analytical_implementation_id"),
        (replace(abi, implementation_id=""), "invalid_implementation_id"),
        (replace(abi, launch_path="torch_composite"), "composite_abi_launch_path"),
        (replace(abi, abi_available=False), "executable_abi_unavailable"),
        (replace(abi, aclnn_symbol=""), "executable_abi_symbol_required"),
        (replace(abi, aclnn_symbol=" \t"), "executable_abi_symbol_required"),
    ):
        legacy_op = replace(op, abi_binding=invalid)
        with pytest.raises(ValueError, match=reason):
            validate_executable_abi(legacy_op.abi_binding)


@pytest.mark.parametrize("implementation_id", ("analytical", "ANALYTICAL", " Analytical "))
def test_analytical_implementation_ids_are_rejected(implementation_id):
    with pytest.raises(ValueError, match="analytical_implementation_id"):
        assert_non_composite_implementation_id(implementation_id)


@pytest.mark.parametrize("launch_path", ("vllm_ascend_csrc", "torch_npu", "ascendc", "tilelang", "third_party_wheel"))
def test_device_provider_launch_paths_are_executable(abi, launch_path):
    assert launch_path in get_args(get_type_hints(ResolvedAbiCapability)["launch_path"])
    provider_binding = replace(abi, launch_path=launch_path)
    assert validate_executable_abi(provider_binding) is provider_binding


def test_pipe_rate_scopes_resolve_once_to_chip_total():
    caps = (PipeCapTerm("mte2_aic", 10.0, "per_aic"), PipeCapTerm("mte2_aiv", 4.0, "per_aiv"),
            PipeCapTerm("l2", 11.0))
    arch = DieMicroarchSpec(4, 8, 1e9, 32, 32, 32, 32, 32, 32,
                           pipe_rate_entries=tuple(PipeRateEntry(ResourceKey(term.pipe), term.max_rate) for term in caps),
                           pipe_rate_scope_entries=tuple(PipeRateScopeEntry(ResourceKey(term.pipe), term.rate_scope) for term in caps[:2]))
    for term, full, active in zip(caps, (40.0, 32.0, 11.0), (20.0, 8.0, 11.0), strict=True):
        assert arch.chip_pipe_rate(term.pipe) == term.resolved_chip_rate(arch) == full
        assert arch.chip_pipe_rate(term.pipe, active_units=Slot.of(2)) == term.resolved_chip_rate(arch, active_units=2) == active
    with pytest.raises(ValueError, match="missing_or_ambiguous"):
        arch.chip_pipe_rate("missing")
    with pytest.raises(ValueError, match="duplicate_pipe_rate_scope"):
        replace(arch, pipe_rate_scope_entries=arch.pipe_rate_scope_entries * 2)
    with pytest.raises(ValueError, match="positive_int"):
        arch.chip_pipe_rate("l2", active_units=Slot.of(0))
    with pytest.raises(ValueError, match="exceed_installed"):
        caps[0].resolved_chip_rate(arch, active_units=5)
    with pytest.raises(ValueError, match="positive_int"):
        caps[0].resolved_chip_rate(replace(arch, aic_count=0))
    with pytest.raises(ValueError, match="finite_and_positive"):
        replace(caps[0], max_rate=inf).resolved_chip_rate(arch)
    assert replace(arch, pipe_rate_scope_entries=()).chip_pipe_rate("mte2_aic") == 10.0


@pytest.mark.parametrize(("name", "kernel_type", "family", "kind"), (
    ("grouped_mat_mul_78", "MIX_AIC", "grouped_gemm", None),
    ("rms_norm", "aclnnAddRmsNormV2", "norm", None),
    ("PagedMlaAttention_45", "AI_CORE", "paged_mla", None),
    ("hcom_allToAllV_12", "HCCL", "collective", "alltoallv"),
    ("aclnnMatmulAllReduce", "MatMul", "collective", "matmul_allreduce"),
    ("aclnnMatmulReduceScatterV2", "MatMul", "collective", "matmul_reducescatter"),
    ("AllGatherMatmul", "AllGather", "collective", "allgather_matmul"),
    ("TopKSoftmax", "TopK", "moe_routing", None),
    ("MoeTopKSoftmax", "TopK", "moe_routing", None),
    ("MoeFinalizeRoutingV2", "AI_VECTOR_CORE", "moe_routing", None),
    ("TopK", "AI_VECTOR_CORE", "sampling", None),
    ("aclnnMm", "", "matrix", None),
    ("QuantBatchMatmulV3", "", "matrix", None),
    ("TransposeBatchMatMul", "", "matrix", None),
    ("ChunkGatedDeltaRule", "", "gdn", None),
    ("fused_gdn_gating_kernel", "", "gdn", None),
    ("FusedKdaGating", "", "kda", None),
    ("FusedRecurrentKda", "", "kda", None),
    ("CausalConv1d", "", "causal_conv", None),
    ("PagedAttention", "", "attention", None),
    ("QuantFlashAttn", "", "attention", None),
    ("EagleQuantBlockSparseAttention", "", "attention", None),
    ("RainFusionAttention", "", "attention", None),
    ("RingAttentionUpdate", "", "attention", None),
    ("KvQuantSparseFlashAttention", "", "mla", None),
    ("MixedQuantSparseFlashMla", "", "paged_mla", None),
    ("MlaPreprocess", "", "mla_prolog", None),
    ("KvRmsNormRopeCacheV2", "", "cache_store", None),
    ("aclnnInnerLightningIndexerV2", "", "sparse_indexer", None),
    ("AscendQuantV3", "", "quant", None),
    ("DynamicBlockQuantV2", "", "quant", None),
    ("DequantSwigluQuant", "", "quant", None),
    ("DequantSituQuant", "", "quant", None),
    ("QuantFourOverSixA5V2", "", "quant", None),
    ("DynamicMxQuant", "", "quant", None),
    ("AdaLayerNormV2", "", "norm", None),
    ("NormRopeConcat", "", "norm", None),
    ("ScatterPaKvCache", "", "cache_store", None),
    ("ClippedSwiglu", "", "elementwise", None),
    ("aclnnMul", "", "elementwise", None),
    ("aclnnAdd", "", "elementwise", None),
    ("aclnnInplaceCopy", "", "elementwise", None),
    ("aclnnSigmoid", "", "elementwise", None),
    ("aclnnGeGlu", "", "elementwise", None),
    ("aclnnGelu", "", "elementwise", None),
    ("aclnnTopKV2", "", "sampling", None),
    ("aclnnMoeInitRoutingV3", "", "moe_routing", None),
    ("aclnnGatherV2", "", "embedding", None),
    ("aclnnScatterUpdate", "", "elementwise", None),
    ("aclnnTriangularSolve", "", "matrix", None),
    ("_flash_attention_gate_kernel", "", "attention", None),
    ("fused_qkvzba_split_reshape_cat_kernel", "", "elementwise", None),
    ("_scatter_k_scale_kernel", "", "cache_store", None),
    ("fused_gdn_prepare_kernel", "", "linear_attention", None),
    ("_layer_norm_fwd_1pass_kernel_npu", "", "norm", None),
    ("aclnnSoftmax", "", "elementwise", None),
    ("aclnnCat", "", "elementwise", None),
    ("_C_ascend.add_rms_norm_bias", "", "norm", None),
    ("add_rms_norm", "", "norm", None),
    ("add_layer_norm", "", "norm", None),
    ("index_topk_postprocess_kernel", "", "sparse_indexer", None),
    ("index_add", "", "elementwise", None),
    ("index_put", "", "elementwise", None),
    ("aclnnAdd_AddAiCore_Add", "Add", "elementwise", None),
    ("aclnnMul_MulAiCore_Mul", "N/A", "elementwise", None),
    ("Index_bfloat16_high_performance_16", "AI_VECTOR_CORE", "embedding", None),
    ("aclnnGatherPaKvCache_GatherPaKvCache_GatherPaKvCache", "GatherPaKvCache", "cache_transfer", None),
    ("_Z15metadata_kernel4Args_interface", "", "sparse_indexer", None),
    ("MoeDistributeDispatchV2", "MIX_AIV", "moe_transport", "mc2_dispatch"),
    ("unmapped", "AI_VECTOR_CORE", "unknown", None),
))
def test_observed_kernel_family_mapping(name, kernel_type, family, kind):
    assert classify_observed_kernel_signature(name, kernel_type) == (family, kind)
    assert family in OBSERVED_KERNEL_FAMILIES
    legacy = ObservedKernel(name, kernel_type, None, 0, 1.0)
    assert legacy.family is None
    assert replace(legacy, family="historical_label").family == "historical_label"


@pytest.mark.parametrize("arch", ("A2", "A3", "A5"))
def test_all_executable_abi_symbols_and_device_expansions_have_observed_families(arch):
    catalog = default_abi_registry().get_snapshot(arch)
    symbols = {
        symbol
        for entry in catalog.entries if entry.available_on_device
        for symbol in (entry.symbol_or_kernel, *entry.device_kernel_expansion)
    }
    assert symbols
    assert not sorted(symbol for symbol in symbols if classify_observed_kernel_signature(symbol, "")[0] == "unknown")


@pytest.mark.parametrize(("fixture", "columns"), (
    ("attention_cache_contracts/dsv2lite_s1.csv", ("Name", "Type")),
    ("kernel_inventory/a3_kernel_details.csv", ("Name", "Type")),
    ("kernel_inventory/a5_op_summary.csv", ("Op Name", "OP Type")),
    ("kernel_inventory/a5_task_time.csv", ("kernel_name", "kernel_type")),
))
def test_captured_device_kernels_have_observed_families(fixture, columns):
    with (_PROFILER_FIXTURES / fixture).open(encoding="utf-8-sig", newline="") as stream:
        signatures = {(row[columns[0]], row[columns[1]]) for row in DictReader(stream)}
    runtime_events = {("N/A", "EVENT RECORD"), ("N/A", "MEMCPY_ASYNC")}
    device_signatures = signatures - runtime_events
    assert device_signatures
    assert not sorted(pair for pair in device_signatures if classify_observed_kernel_signature(*pair)[0] == "unknown")


def test_a2_ascend910b4_captured_device_kernels_have_observed_families():
    db = open_database(_PROFILER_FIXTURES / "structure_module" / "capture.db", policy=SqlitePolicy(readonly=True))
    assert db is not None
    with closing(db):
        signatures = db.execute(
            "SELECT names.value, types.value FROM TASK JOIN COMPUTE_TASK_INFO USING (globalTaskId) "
            "JOIN STRING_IDS names ON names.id = COMPUTE_TASK_INFO.name "
            "JOIN STRING_IDS types ON types.id = COMPUTE_TASK_INFO.opType"
        ).fetchall()
    assert {tuple(row) for row in signatures} == {
        ("aclnnAddmm_MatMulCommon_MatMulV2", "MatMulV2"), ("aclnnRelu_Relu_Relu", "Relu"),
    }
    assert {classify_observed_kernel_signature(*row) for row in signatures} == {
        ("matrix", None), ("elementwise", None),
    }


def test_law5_policies_preserve_bands_and_type_parity_payloads():
    for band, median, p90, atol in zip(("A", "B", "C"), (2, 6, 12), (4, 9, 18), (0, 0, 1.5), strict=True):
        policy = Law5TolerancePolicy(band)
        assert (policy.median_ape_pct, policy.p90_ape_pct, policy.absolute_tolerance_us(19.99)) == (median, p90, atol)
        assert policy.absolute_tolerance_us(20.0) == 0.0
    with pytest.raises(ValueError, match="unknown_law5_volatility_band"):
        Law5TolerancePolicy("D")
    buckets = (("cube", 30.0), ("vector", 20.0), ("hbm", 30.0), ("comm", 10.0), ("host", 10.0))
    parity = FiveBucketShareParity(buckets, buckets, "pass")
    deltas = (CounterfactualDeltaVerdict("prefill-tiling", -1.0, -1.5, "pass"),)
    topology = TopologyRankVerdict((("tp2",), ("tp4",)), (("tp2", "tp4"),), "insufficient_evidence")
    verdict = Law5BenchmarkVerdict("kernel", "body", policy, 5, 1.5, 3.5, "insufficient_evidence",
                                   parity, deltas, topology)
    assert (verdict.share_parity, verdict.counterfactual_deltas, verdict.topology_rank) == (parity, deltas, topology)
    with pytest.raises(ValueError, match="five_distinct_buckets"):
        replace(parity, observed_share_pct=buckets[:-1])
    with pytest.raises(FrozenInstanceError):
        verdict.status = "pass"


@pytest.mark.parametrize("value", (inf, -inf, nan))
def test_law5_counterfactual_deltas_must_be_finite(value):
    delta = CounterfactualDeltaVerdict("prefill-tiling", 0.0, -1.5, "pass")
    for field in ("predicted_delta_us", "observed_delta_us"):
        with pytest.raises(ValueError, match="law5_counterfactual_deltas_must_be_finite"):
            replace(delta, **{field: value})


def test_law5_benchmark_verdict_validates_sample_count_status_and_ape():
    verdict = Law5BenchmarkVerdict("kernel", "body", Law5TolerancePolicy("A"), 0, None, None, "insufficient_evidence")
    for value in (-1, nan):
        with pytest.raises(ValueError, match="law5_sample_count_must_be_non_negative_int"):
            replace(verdict, sample_count=value)
    with pytest.raises(ValueError, match="unknown_law5_verdict_status"):
        replace(verdict, status="pending")
    for field in ("mape_pct", "median_ape_pct", "p90_ape_pct"):
        assert getattr(replace(verdict, **{field: 0.0}), field) == 0.0
        for value in (-1.0, inf, -inf, nan):
            with pytest.raises(ValueError, match="law5_ape_must_be_finite_and_non_negative"):
                replace(verdict, **{field: value})


def test_attention_and_moe_transport_builder_contracts(abi):
    assert {"gqa", "mla", "kda", "gdn", "dcp", "linear_attention", "mqsmla"} == CANONICAL_ATTENTION_KINDS
    assert TypedAttentionGraphBuilder._is_protocol
    for method in ("gqa", "mla", "kda", "gdn", "dcp"):
        assert tuple(signature(getattr(TypedAttentionGraphBuilder, method)).parameters) == (
            "self", "graph", "rank", "node",
        )
    assert "CanonicalOriginSpine" in StepEvaluator.__doc__
    moe = MoeTransportBindingContract("routed_expert", replace(abi, comm_quant_mode=Slot.of(2)))
    assert moe.comm_quant_mode == moe.abi_binding.comm_quant_mode.value == 2
    with pytest.raises(ValueError, match="executable_abi_symbol_required"):
        replace(moe, abi_binding=replace(abi, aclnn_symbol=""))


def test_solved_cells_require_every_active_memory_role():
    capacity = MemoryCapacityReceipt(100, 90, 20, 3, 2, 5, 30, 60, True)
    decode = replace(capacity, kv_cache_bytes=8, total_used_bytes=35, headroom_bytes=55)
    colocated = role_memory_capacity_receipts("colocated", colocated=Slot.of(capacity))
    pd = role_memory_capacity_receipts("pd_disaggregated", prefill=Slot.of(capacity), decode=Slot.of(decode))
    assert colocated == (RoleMemoryCapacityReceipt("colocated", capacity),)
    assert pd == (RoleMemoryCapacityReceipt("prefill", capacity), RoleMemoryCapacityReceipt("decode", decode))
    assert asdict(pd[1])["receipt"]["kv_cache_bytes"] == 8
    assert role_memory_capacity_receipts("pd_decode", decode=Slot.of(decode)) == pd[1:]
    assert role_memory_capacity_receipts("pd_prefill", prefill=Slot.of(capacity)) == pd[:1]
    for mode, by_role in (("colocated", {}), ("pd_disaggregated", {"prefill": Slot.of(capacity)}),
                          ("pd_prefill", {"prefill": Slot.of(capacity), "decode": Slot.of(decode)})):
        with pytest.raises(ValueError, match="memory_capacity_roles_mismatch"):
            role_memory_capacity_receipts(mode, **by_role)
    with pytest.raises(ValueError, match="missing_or_invalid_role_memory_capacity"):
        RoleMemoryCapacityReceipt("colocated", MemoryCapacityReceipt(0, 0, 0, 0, 0, 0, 0, 0, True))


def test_kernel_receipt_can_carry_exact_l2_miss_bytes():
    receipt = EvaluatedKernelReceipt(
        (0, 0, 1, "norm"), "aclnnRmsNorm", "norm", 0, "AIV", 0, 2.0, 1.0, 1.0,
        0, 16, 0, 16, 0, 0, 0, 0, "hbm", l2_hit_bytes=8, l2_miss_bytes=Metric.present(16),
    )
    assert (receipt.l2_hit_bytes, receipt.l2_miss_bytes.value) == (8, 16)
    with pytest.raises(ValueError, match="kernel_receipt_invalid_l2_miss_bytes"):
        replace(receipt, l2_miss_bytes=Metric.present(-1))


def test_native_readiness_uses_real_catalogs_and_distinguishes_build_from_execution(monkeypatch):
    requests = []

    def build(*, check_only):
        requests.append(check_only)
        return {"ok": True, "library_ready": not check_only,
                "cache_path": None if check_only else "/test/lib", "reason": "library_not_built"}

    monkeypatch.setattr(accel_build, "build_accel", build)
    monkeypatch.setattr(runtime_advisor, "_probe_native_step", lambda path, status: False)
    check = runtime_advisor.probe_native_execution_readiness()
    assert check == runtime_advisor.NativeExecutionReadiness(False, False, True, "python_fallback", "library_not_built")
    built = runtime_advisor.probe_native_execution_readiness(compile_accel=True)
    assert built == runtime_advisor.NativeExecutionReadiness(True, False, True, "python_fallback", "native_step_unverified")
    monkeypatch.setattr(runtime_advisor, "_probe_native_step", lambda path, status: path == "/test/lib")
    assert runtime_advisor.probe_native_execution_readiness(compile_accel=True) == (
        runtime_advisor.NativeExecutionReadiness(True, True, True, "c11_accel", None)
    )
    assert requests == [True, False, False]
