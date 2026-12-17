# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet backend fixtures for spec_oracle tests without legacy frontend imports."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import replace_abi_snapshot
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.parameter_obligations import (
    CatalogRoutedOccurrence,
    CatalogRoutingRank,
)
from mindie_agent.sim.hub.abi_resolver import (
    DCCI_AFTER_KERNEL_END,
    SUPERKERNEL_FAMILY,
    load_cann_abi_snapshot,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering.types import abi_dtype
from mindie_agent.sim.hub.lowering.types import port as _declared_abi_port
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, InvocationFloorEntry
from mindie_agent.sim.ir.domain_types import ResourceKey
from mindie_agent.sim.ir.hub_contracts import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.logical_graph import SuperKernelRegionSpec
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalTensorLayout,
    TensorPortContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.window_lag import OneHopDirectDma
from mindie_agent.sim.modeling.contracts import ResourceChoiceProgram
from mindie_agent.sim.modeling.linear_program import check_farkas_dual, solve_farkas_dual
from mindie_agent.sim.prediction.evaluation import context_for
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.offload import OffloadPolicy, StateAccess, offload_resources
from mindie_agent.sim.prediction.offload.policy import _IntervalAttempt
from mindie_agent.sim.prediction.operators.moe_routing.leaf import select_moe_init_routing_tiling
from mindie_agent.sim.prediction.pd_connector import PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.structure import normalize_case
from mindie_agent.sim.prediction.structure_types import LogicalIterationWork
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot, AbiQueryKey, AbiShapeConstraints
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.runtime_policies import (
    RuntimeAdmissionPolicy,
    RuntimeShardingOverrides,
)
from mindie_agent.sim.schema.step import NS_PER_MS, StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from scripts.ci.check_sim_wave5r1_gates import SINGLE_RECEIPT, check_source

_ROOT = Path(__file__).resolve().parents[3]
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DCCI_FLOOR_MS = 0.025
_A3 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_QWEN3 = "qwen3-30b-a3b"

_CERTIFIED_WORDS = (
    ("deepseek-v3.2", (61,), (6,), (0, 1, 2, 3, 4, 60)),
    ("qwen3.5-35b-a3b", (40,), (8,), (0, 1, 2, 3, 36, 37, 38, 39)),
    ("qwen3.5-35b-a3b", (20, 20), (8, 8), (*range(8), *range(32, 40))),
    ("glm-5.3-flash", (45,), (9,), (0, 1, 2, 3, 40, 41, 42, 43, 44)),
    (_QWEN3, (48,), (4,), (0, 1, 46, 47)),
)

_FROZEN_WORKLOADS = (
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp1_tp2_ep2_eager", "decode_c1_p256_o32", _A3_9382, 1, 2, 2, 1, 256),
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp1_tp2_ep2_eager", "decode_c4_p512_o32", _A3_9382, 1, 2, 2, 4, 512),
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp2_tp1_ep2_eager", "decode_c2_p256_o32", _A3_9382, 2, 1, 2, 2, 256),
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp2_tp1_ep2_eager", "decode_c8_p512_o32", _A3_9382, 2, 1, 2, 8, 512),
    ("a3_qwen3_30b_a3b_ep4_forced_lb_aclgraph", "dp4_tp1_ep4_eager", "decode_c4_p256_o32", _A3, 4, 1, 4, 4, 256),
    ("a3_qwen3_30b_a3b_ep4_forced_lb_aclgraph", "dp4_tp1_ep4_eager", "decode_c8_p512_o32", _A3, 4, 1, 4, 8, 512),
)


@dataclass(frozen=True, slots=True)
class _Geometry:
    allocated: tuple[int, ...]
    valid: tuple[int, ...]
    owner: int = 0


def slice_model_layers(model: ModelSpec, layers: int) -> ModelSpec:
    """Slice a catalog ModelSpec to the requested layer count without mutating source."""
    if layers == model.layers:
        return model
    plans = LayerSequence.from_layers(
        replace(model.layer_plans[idx % len(model.layer_plans)], index=idx, kv_owner_layer_id=idx, index_k_owner_layer_id=idx)
        for idx in range(layers)
    )
    return replace(model, layers=layers, body_layers=layers, layer_plans=plans)


def build_backend_case(
    model_key: str,
    sku: str,
    *,
    layers: int | None = None,
    dp: int = 1,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
    dcp: int = 1,
    num_devices: int | None = None,
    prompt_tokens: int = 128,
    output_tokens: int = 32,
    concurrency: int = 1,
    quant: str | None = None,
    runtime_stack: str = "vllm-ascend",
    moe_recipe: str = "alltoall",
    kernels: Mapping[str, object] | None = None,
    sharding_overrides: RuntimeShardingOverrides | None = None,
    admission_mode: SimulationAdmissionMode = _PROBE,
) -> Case:
    """Construct a typed backend Case directly from catalog + hardware + runtime contracts."""
    model = load_model(model_key)
    if layers is not None:
        model = slice_model_layers(model, layers)
    if quant is not None:
        model = replace(model, quant=Slot.of(QuantSpec(quant, weight_format=quant, activation_format=quant)))
    total_devices = num_devices if num_devices is not None else max(dp * tp * pp, ep * pp, 1)
    machine = parse_hardware({"backend": "ascend", "sku": sku, "num_devices": total_devices})
    parallel = ParallelSpec(dp=dp, tp=tp, ep=ep, pp=pp, cp=dcp)
    runtime = Software(
        parallel=parallel,
        stack_impl=runtime_stack,
        moe_recipe=moe_recipe,
        routing={"policy": "balanced"},
        kernels=dict(kernels) if kernels is not None else {},
        sharding_overrides=sharding_overrides if sharding_overrides is not None else RuntimeShardingOverrides(),
        admission=RuntimeAdmissionPolicy(stage_e_admission_mode=admission_mode.value),
    )
    requests = tuple(RequestSpec(f"r{idx}", 0.0, prompt_tokens, output_tokens) for idx in range(concurrency))
    return normalize_case(Case(machine=machine, model=model, workload=WorkloadSpec(requests), runtime=runtime))


def assert_global_bound_contracts() -> int:
    """Verify global Farkas dual rejects fixed-mode local bounds over a choice set."""
    full = ResourceChoiceProgram(1, (0,), (((10,), (6,)),))
    fixed = ResourceChoiceProgram(1, (10,), ())
    local, _ = solve_farkas_dual(fixed)
    global_bound, _ = solve_farkas_dual(full)
    assert check_farkas_dual(fixed, local) and local.lower_bound_ns == 10
    assert not check_farkas_dual(full, local)
    assert check_farkas_dual(full, global_bound)
    assert not check_farkas_dual(full, replace(global_bound, lower_bound_ns=10))
    return global_bound.lower_bound_ns


def project_sealed_winner(receipt, plan, request):
    """Project sealed winner ExportBundle once Wave 1 surface projection lands."""
    del receipt, plan, request
    raise ModelingError("sealed_winner_export_projection_requires_wave1_surface")


def assert_single_receipt_static() -> None:
    """Check clean-sheet reporting/agent/export surfaces obey SIM-SINGLE-RECEIPT-01."""
    paths = (
        "mindie_agent/sim/modeling/report_builder.py",
        "mindie_agent/sim/agent/api.py",
        "mindie_agent/sim/export/surface_validation.py",
        "mindie_agent/sim/export/xlsx_summary.py",
    )
    for path in paths:
        assert not [
            item for item in check_source(path, ast.parse((_ROOT / path).read_bytes()))
            if item.rule == SINGLE_RECEIPT
        ]


def _superkernel_query(op: PhysicalKernelOp, hw, symbol: str) -> AbiQueryKey:
    def ports(items):
        return tuple(_declared_abi_port(p.port_name, abi_dtype(p.dtype), p.logical_shape, p.storage_format)
                     for p in items)

    return AbiQueryKey.create(
        soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=symbol, graph_motif=op.family,
        model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=ports(op.input_ports), outputs=ports(op.output_ports), rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False,
        has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
        enabled_stack_passes=frozenset(), stack_or_cann_version="9.3",
    )


def _ordinary_a5_kernel(family: str) -> PhysicalKernelOp:
    if family == "attention":
        abi = ResolvedAbiCapability(
            "fused_infer_attention_score", "aclnnFusedInferAttentionScore", True,
            Slot(), "cann_aclnn", "caller", Slot(), abi_id="aclnnFusedInferAttentionScore",
        )
        q_l = PhysicalTensorLayout("q", (1, 64, 128), (1, 64, 128), "ND", DTypeCode.BF16, 16384, 16384, 0)
        k_l = PhysicalTensorLayout("k", (128, 8, 128), (128, 8, 128), "ND", DTypeCode.BF16, 262144, 262144, 0)
        v_l = PhysicalTensorLayout("v", (128, 8, 128), (128, 8, 128), "ND", DTypeCode.BF16, 262144, 262144, 0)
        o_l = PhysicalTensorLayout("out", (1, 64, 128), (1, 64, 128), "ND", DTypeCode.BF16, 16384, 16384, 0)
        return PhysicalKernelOp(
            (0, 0, 0, "attn_0"), ("attn_0",), "attention", abi, (q_l, k_l, v_l), (o_l,),
            AttentionKernelSpec(
                variant="gqa_decode", phase="decode", batch_size=1, query_tokens=1,
                num_q_heads=64, num_kv_heads=8, head_dim=128, v_head_dim=128,
                sequences=((1, 128),),
            ),
            0, Slot(), 0, "aclgraph_full", (), (),
            input_ports=(
                TensorPortContract("q", "ND", DTypeCode.BF16, (1, 64, 128), (1, 64, 128), 16384, 16384),
                TensorPortContract("k", "ND", DTypeCode.BF16, (128, 8, 128), (128, 8, 128), 262144, 262144),
                TensorPortContract("v", "ND", DTypeCode.BF16, (128, 8, 128), (128, 8, 128), 262144, 262144),
            ),
            output_ports=(TensorPortContract("out", "ND", DTypeCode.BF16, (1, 64, 128), (1, 64, 128), 16384, 16384),),
            capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
        )
    abi = ResolvedAbiCapability(
        "aclnnSwiGlu", "aclnnSwiGlu", True, Slot(), "cann_aclnn", "caller", Slot(), abi_id="aclnnSwiGlu",
    )
    x_l = PhysicalTensorLayout("x", (1, 1024), (1, 1024), "ND", DTypeCode.BF16, 2048, 2048, 0)
    y_l = PhysicalTensorLayout("y", (1, 512), (1, 512), "ND", DTypeCode.BF16, 1024, 1024, 0)
    return PhysicalKernelOp(
        (0, 0, 0, "swiglu_0"), ("swiglu_0",), "swiglu", abi, (x_l,), (y_l,),
        VectorNormKernelSpec(rows=1, width=512),
        0, Slot(), 0, "aclgraph_full", (), (),
        input_ports=(TensorPortContract("x", "ND", DTypeCode.BF16, (1, 1024), (1, 1024), 2048, 2048),),
        output_ports=(TensorPortContract("y", "ND", DTypeCode.BF16, (1, 512), (1, 512), 1024, 1024),),
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )


@pytest.fixture(params=(
    ("attention", "MIX_AIC", "superkernel_mix_aic", "sk_262_TestMixedBody"),
    ("swiglu", "AI_VECTOR_CORE", "superkernel_aiv", "sk_263_TestVectorBody"),
))
def region_inputs(request):
    family, core, motif, symbol = request.param
    ordinary = _ordinary_a5_kernel(family)
    hw = resolve_hardware_env("Ascend950DT_9582")
    arch = hw.microarch.value
    hw = replace(hw, microarch=Slot.of(replace(
        arch, invocation_floor_entries=(
            *arch.invocation_floor_entries,
            InvocationFloorEntry(ResourceKey(DCCI_AFTER_KERNEL_END), _DCCI_FLOOR_MS),
        ),
    )))
    region = SuperKernelRegionSpec(
        "sk-region", ((0, ordinary.occurrence_key[-1]),), "test-compiler", symbol,
        dcci_after_kernel_end=Slot.of((".*",)), compiler_receipt_sha256=Slot.of("a" * 64),
    )
    query = _superkernel_query(ordinary, hw, symbol)
    old = resolve_abi_registry().get_snapshot("A5")
    snapshot = load_cann_abi_snapshot("A5")
    source = next(row for row in old.entries if row.abi_id == ordinary.abi_binding.abi_id)
    row = replace(
        source, entry_id=f"{symbol}-joint-probe", abi_id=symbol, symbol_or_kernel=symbol,
        backend_kind="cann_aclnn", role=SUPERKERNEL_FAMILY, graph_motif=motif,
        device_kernel_expansion=(symbol,), dtype_tuple=(tuple(port.dtype for port in query.operands),),
        allowed_output_tuples=(tuple(port.dtype for port in query.outputs),),
        shape_constraints=AbiShapeConstraints(), allowed_activations=frozenset({"none"}),
        verified_cann_versions=(snapshot.cann_version,),
    )
    replace_abi_snapshot(AbiCatalogSnapshot.create(
        "A5", old.sku_id, old.stack_or_cann_version, (*old.entries, row), schema_version=old.schema_version,
    ))
    try:
        yield ordinary, hw, region, core, query, snapshot
    finally:
        replace_abi_snapshot(old)


@pytest.fixture
def routing_receipts():
    def build(model: ModelSpec, indices, *, tokens: int = 4, experts: int | None = None):
        rows = []
        for index in indices:
            layer = model.layer_plans[index]
            if layer.ffn != "moe":
                continue
            count = experts or layer.num_experts
            tiler = select_moe_init_routing_tiling(
                tokens=tokens, top_k=layer.top_k, cols=2048, experts=count,
                elem_bytes=2, arch_family="A5", aiv_core_num=64, total_ub_bytes=262144,
            )
            dispatch = "mc2" if tokens <= 64 else ("allgather" if layer.top_k >= 16 else "alltoall")
            rows.append(CatalogRoutedOccurrence(
                index, count, layer.top_k, layer.router_groups or 1,
                layer.router_group_topk or 1, "bf16", 2048, 262144, 64,
                (CatalogRoutingRank(0, 0, count, tokens, tiler.emitted_mode, dispatch),),
            ))
        return tuple(rows)
    return build


def _attempt(name, start, finish, lo=0, hi=4, *, success=True, key=("kv", 7), amount=None):
    width = hi - lo if amount is None else amount
    return _IntervalAttempt(key, lo, hi, start, finish, OneHopDirectDma(
        payload_bytes=width, attempt_id=Slot.of(name), committed=success,
        failed_bytes=0 if success else width, endpoint_read_bytes=Slot.of(width),
        endpoint_write_bytes=Slot.of(width),
    ))


@pytest.fixture(scope="module")
def moe_case() -> Case:
    return build_backend_case(
        _QWEN3, "Ascend950DT_9582", dp=1, tp=1, ep=1,
        prompt_tokens=512, output_tokens=32, concurrency=1,
    )


def _execution(case: Case, policy: OffloadPolicy, *, slow_rc: bool = False):
    rows = offload_resources(policy, "test:", 1, 2)
    if slow_rc:
        rows = [replace(row, rate=4) if row.name == "test:pcie_rc:h2d" else row for row in rows]
    engine = Engine((*rows, Resource("hbm0", 32, "bytes"), Resource("hbm1", 32, "bytes")), trace_limit=512)
    return SimpleNamespace(
        case=case, engine=engine, namespace="test:", offload_policy=policy, stage_dies={},
        stage_names={(0, 0): {"hbm": "hbm0"}, (0, 1): {"hbm": "hbm1"}},
    )


def _policy(**options) -> OffloadPolicy:
    return replace(OffloadPolicy(
        ddr_bw_gbps=0.000032, ddr_bw_util=1, ddr_latency_us=0,
        ssd_bw_gbps=0.000032, ssd_bw_util=1, ssd_latency_us=0,
    ), **options)


def _work() -> LogicalIterationWork:
    return LogicalIterationWork(
        (), IterationPlan((RequestView("req", 1, 8, True, "decode"),)), 1, 1, 1, EMPTY_SLOT, "decode", "test",
    )


def _access(name: str, direction: str, *, span=((0, 4),), payload: int = 4) -> StateAccess:
    return StateAccess(name, name, "req", 0, 0, direction, storage="kv", span=span, bytes=payload)


def _leaf(edges) -> LeafExecutionProgram:
    occurrence = (0, 0, 0, "lag")
    lineage = CaptureAndCalibrationLineage(
        occurrence, ("lag",), "matrix", "test", "", "AIC",
        CaptureEligibility(True, "eager", "device_kernel"), TheoreticalLowerBound(0, 0, 0),
    )
    return LeafExecutionProgram(
        occurrence, "matrix", "test", "dag", ResourceWorkTerms(), lineage,
        StreamOverlapContract(0, "compute_main"),
        stages=(LeafStageSpec("read", latency_ms=2), LeafStageSpec("write", latency_ms=3)),
        sync_edges=edges,
    )


def _replay(case: Case, engine: Engine, namespace: str) -> DeclaredGraphReplay:
    evaluation = context_for(case, None, None, None)
    return DeclaredGraphReplay(
        case, evaluation.cost, bindings=evaluation.bindings, evaluation=evaluation,
        engine=engine, namespace=namespace, include_submission=False,
    )


def _handoff(request: str, *ranks: int) -> PDHandoff:
    return PDHandoff.build(request, (PDTransfer(rank, rank, 100) for rank in ranks))


@pytest.fixture
def two_die_handoff():
    case = build_backend_case(
        "qwen3-8b", "Ascend950DT_9582", layers=1, prompt_tokens=4, output_tokens=2,
        tp=2, dp=1, num_devices=2,
    )
    dies = tuple(replace(die, rates=tuple(
        (name, 1_000.0 if name == "hbm" else rate) for name, rate in die.rates
    )) for die in case.machine.dies)
    case = replace(case, machine=replace(case.machine, dies=dies))
    engine = Engine(())
    execution = {pool: _replay(case, engine, f"{pool}:") for pool in ("prefill", "decode")}
    ranks = {
        pool: {die.rank: (0, 0, index) for index, die in enumerate(replay.stage_dies[0, 0])}
        for pool, replay in execution.items()
    }
    return engine, execution, ranks


@pytest.fixture(scope="module")
def priced_step():
    case = build_backend_case(
        "qwen3-8b", "Ascend950DT_9582", layers=1, prompt_tokens=4, output_tokens=2,
        tp=1, dp=2, num_devices=2,
    )
    view = RequestView("request", 4, 0, True, "prefill")
    priced = CanonicalOriginSpine._evaluate_sla_step(
        case, StepRequest("prefill", 4, 0, admission_mode=_PROBE, scope="model", requests=(view,)),
    )
    span_ns = 100 * NS_PER_MS
    extra_wait_ns = span_ns - priced.summary.step_span_ns
    origin = replace(priced, summary=replace(
        priced.summary, step_span_ns=span_ns, step_span_us=100_000.0,
        idle_or_wait_ns=priced.summary.idle_or_wait_ns + extra_wait_ns,
    ))
    return case, view, origin
