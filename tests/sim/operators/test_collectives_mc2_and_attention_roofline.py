# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compulsory attention work and captured device communication service."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import build_typed_replay, submit_iteration_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import (
    DramService,
    KernelResourceWork,
    _scheduled_pipe_times_us,
    _step_resource_cut,
    kernel_roofline,
    step_roofline,
)
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureEligibility,
    RoutingRealizationContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    MoeDispatchKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.operators.collectives.leaf import CollectiveLeaf
from mindie_agent.sim.prediction.operators.mc2.leaf import Mc2PhysicsKernel
from mindie_agent.sim.prediction.runtime.host_submission import STARS_CREDITS_PER_DIE
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.public.api_support import compile_origin_step, evaluate_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_A5_PR = "Ascend950PR_9579"
_SKUS = (_A5, _A5_PR, _A3_9382, _A3_9362, _A2)
_CAPTURE_MODES = ("aclgraph_full", "aclgraph_piecewise", "eager")
_DECODE4 = StepRequest("decode", tokens=1, sequences=4, context=1024, scope="model")
_COLLECTIVES = (
    ("allreduce", "HcclAllReduce"), ("allgather", "HcclAllGather"),
    ("reduce_scatter", "HcclReduceScatter"), ("alltoall", "HcclAlltoAll"),
)


def _evaluate(
    model: str, sku: str, request: StepRequest, *, tp: int = 1, dp: int = 1,
    ep: int = 1, sp: bool = False, quant: str = "w8a8", moe_comm_mode: str | None = None,
    capture: str = "full", layers: int | None = 1,
) -> EvaluatedOriginReceipt:
    case = compose_case(model, sku, options={
        "layers": layers, "graph_capture_mode": capture, "concurrency": request.sequences,
        "prompt_tokens": request.context or request.tokens, "output_tokens": 8,
        "tp": tp, "dp": dp, "ep": ep, "sp": sp, "quant": quant, "moe_comm_mode": moe_comm_mode,
    })
    spine, _, _, plan = compile_origin_step(case, request)
    return evaluate_origin_step(spine, plan, request, ReplayOptions())


def _standalone(hw, family, symbol, spec, *, tier="d2d_intra_node", ranks=4, implementation=None):
    topology = hw.fabric.value.tier(tier).value
    group = HcclCommGroup(
        "tp:standalone", tuple(range(ranks)), "RoCE" if tier == "d2d_inter_node" else "HCCS",
        fabric_tier=tier, link_semantics=topology.semantics,
        effective_rank_peak_gbps=topology.aggregate_physical_peak_gbps(ranks),
    )
    abi = ResolvedAbiCapability(
        implementation or family, symbol, True, Slot(),
        "aclnn" if isinstance(spec, MoeDispatchKernelSpec) else "hccl", "caller", Slot(),
        hccl_expansion_mode=Slot.of("CCU_SCHED" if hw.soc_arch == "A5" else "AIV"),
    )
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, abi, (), (), spec, 0, Slot.of(group), 0, "aclgraph_full", (), (),
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )


def _lower(op: PhysicalKernelOp, hw: ResolvedHardwareEnv):
    builder = Mc2PhysicsKernel() if isinstance(op.spec, MoeDispatchKernelSpec) else CollectiveLeaf()
    return lower_leaf_program(builder.build_program(op, hw).bind_vector_service(dict(hw.vector_peaks_tflops)), hw)


def _plan(hw, op):
    return PhysicalKernelPlan("", hw, "test", "", ((0, (op,)),), (), ())


def _stage_times(hw, op, leaf):
    floors = dict.fromkeys(("aic", "aiv", "hbm", "l2", "link", "launch"), 0.0)
    return _scheduled_pipe_times_us(op, leaf, hw, floors, op.hccl_group.value, "link")


def _assert_step_conservation(summary, kernels):
    assert 0 < summary.l_star_step_us <= summary.step_span_us
    assert summary.l_star_step_us <= sum(row.l_star_us for row in kernels if row.occurrence_key[2] == 0) + 1e-9


def _check_single_kernel_step(hw, op):
    replay = build_typed_replay(_plan(hw, op), (op,), _lower)
    (row,) = replay.kernels
    (work,) = replay.kernel_work
    summary = StepSummaryMetrics(replay.duration_us, 0, 0, 0, 0, 0, 1,
                                 Metric.unobserved(), Metric.unobserved(), 0, 0)
    summary = step_roofline(summary, replay.kernels, hw, scalar_ranks=replay.scalar_ranks,
                            critical_path_us=replay.critical_path_us, kernel_work=Slot.of(replay.kernel_work))
    assert (work.rank, work.fabric_tier) == (0, op.hccl_group.value.fabric_tier)
    assert 0 < work.compulsory_link_us <= summary.l_star_resource_cut_us <= row.l_star_us + 1e-9
    _assert_step_conservation(summary, replay.kernels)
    return row


@pytest.mark.parametrize("family,spec", (
    ("attention", AttentionKernelSpec()),
    ("allreduce", CollectiveKernelSpec()),
    ("allreduce", VectorNormKernelSpec()),
))
def test_missing_compulsory_hbm_floor_preserves_physical_dram(family, spec):
    hw = resolve_hardware_env(_A5)
    op = _standalone(hw, "allreduce", "HcclAllReduce", CollectiveKernelSpec(payload_bytes=16_384))
    base = _lower(op, hw).source
    work = ResourceWorkTerms(hbm_read_bytes=1024**2, hbm_write_bytes=1024**2)
    leaf = replace(base, family=family, total_work=work, stages=(LeafStageSpec("copy", work),), sync_edges=(),
                   lineage=replace(base.lineage, theoretical_bound=TheoreticalLowerBound(0, 0, 0)))
    row, physical = kernel_roofline(replace(op, family=family, spec=spec), hw, 0, 100, Slot.of(leaf))
    assert physical.dram.read_bytes == row.hbm_read_bytes == work.hbm_read_bytes
    assert physical.dram.write_bytes == row.hbm_write_bytes == work.hbm_write_bytes
    assert row.l_star_us == pytest.approx(row.capture_lineage.value.theoretical_bound.hbm_floor_us)
    assert row.l_star_us > 0


def test_vector_norm_allreduce_uses_the_collective_hbm_floor():
    hw = resolve_hardware_env(_A3_9362)
    op = _standalone(hw, "allreduce", "HcclAllReduce", VectorNormKernelSpec(rows=4, width=4096))
    leaf = _lower(op, hw).source
    row, physical = kernel_roofline(op, hw, 0, 100, Slot.of(leaf))
    assert row.hbm_read_bytes > physical.dram.read_bytes > 0
    assert row.hbm_write_bytes > physical.dram.write_bytes > 0
    assert row.capture_lineage.value.theoretical_bound.hbm_floor_us == leaf.lineage.theoretical_bound.hbm_floor_us


@pytest.mark.parametrize("family,spec,stage", (
    ("barrier", CollectiveKernelSpec(), LeafStageSpec("barrier", latency_ms=0.004)),
    ("attention", AttentionKernelSpec(), LeafStageSpec("score_fixpipe_sync", latency_ms=0.001)),
    ("attention", AttentionKernelSpec(), LeafStageSpec("pv_fixpipe_sync", latency_ms=0.001)),
    ("mc2_protocol", MoeDispatchKernelSpec(), LeafStageSpec(
        "route_pack", ResourceWorkTerms(hbm_read_bytes=4096, mte2_aiv_bytes=4096), latency_ms=0.001,
    )),
    ("mc2_protocol", MoeDispatchKernelSpec(), LeafStageSpec(
        "dispatch_local_gm", ResourceWorkTerms(hbm_write_bytes=4096, mte3_bytes=4096), latency_ms=0.001,
    )),
))
def test_communicator_does_not_make_local_stages_link_work(family, spec, stage):
    hw = resolve_hardware_env(_A3_9382)
    template = _standalone(hw, "allreduce", "HcclAllReduce", CollectiveKernelSpec(payload_bytes=16_384))
    base = _lower(template, hw).source
    op = replace(template, family=family, spec=spec,
                 abi_binding=replace(template.abi_binding, implementation_id=family))
    leaf = replace(base, family=family, total_work=stage.work, stages=(stage,), sync_edges=())
    times = _stage_times(hw, op, leaf)
    assert times["link"] == 0
    if family == "barrier":
        row, _ = kernel_roofline(op, hw, 0, 4, Slot.of(leaf))
        assert row.bound_type == "overlap_wait"


def test_copy_pipe_l2_hits_contribute_service_without_dram_bytes():
    hw = resolve_hardware_env(_A5)
    op = _standalone(hw, "allreduce", "HcclAllReduce", CollectiveKernelSpec(payload_bytes=16_384))
    base = _lower(op, hw).source
    access = DirectionalHbmAccess(0, "read", 8192, 8192, 8192, 0, 512, 0, "mte2_aic", l2_hits_on_copy_pipe=True)
    stage = LeafStageSpec("read", hbm_accesses=(access,), caps=(PipeCapTerm("mte2_aic", 1e6),))
    leaf = replace(base, total_work=stage.work, stages=(stage,), sync_edges=())
    times = _stage_times(hw, op, leaf)
    assert times["hbm"] == pytest.approx(8.192)
    assert times["l2"] == 0
    row, _ = kernel_roofline(op, hw, 0, 8.192, Slot.of(leaf))
    assert (row.hbm_total_bytes, row.l2_hit_bytes, row.bound_type) == (0, 8192, "hbm")


@pytest.mark.parametrize("sku,tier,ranks,payload", (
    *[(sku, "d2d_intra_node", 4, 16_384) for sku in _SKUS],
    (_A3_9362, "d2d_intra_node", 8, 16_384),
    (_A3_9362, "d2d_intra_node", 16, 16_384),
    (_A5, "d2d_intra_node", 4, 64 * 1024**2),
    (_A3_9382, "d2d_intra_package", 2, 16_384),
    (_A3_9382, "d2d_inter_node", 4, 1024**2),
))
@pytest.mark.parametrize("collective,symbol", _COLLECTIVES)
def test_collective_step_bound_and_capture_order(sku, tier, ranks, payload, collective, symbol):
    hw = resolve_hardware_env(sku)
    op = _standalone(hw, collective, symbol, CollectiveKernelSpec(collective=collective, payload_bytes=payload),
                     tier=tier, ranks=ranks)
    full, piecewise, eager = (_check_single_kernel_step(hw, replace(op, capture_mode=mode)) for mode in _CAPTURE_MODES)
    assert full.duration_us <= piecewise.duration_us + 1e-9 <= eager.duration_us + 2e-9
    if collective in {"allreduce", "allgather"}:
        assert full.bound_type == piecewise.bound_type == eager.bound_type == "link"


def test_step_fabric_cut_sums_compulsory_service_by_rank_and_tier():
    hw = resolve_hardware_env(_A3_9382)
    first = KernelResourceWork(0, DramService(), 0, 0, 0, 0, "d2d_intra_node", 2)
    rows = (
        first, replace(first, compulsory_link_us=3),
        replace(first, fabric_tier="d2d_inter_node", compulsory_link_us=4),
        replace(first, rank=1, compulsory_link_us=4),
    )
    assert _step_resource_cut(hw, rows, frozenset()) == 5


@pytest.mark.parametrize("sku", _SKUS)
@pytest.mark.parametrize("tp,sp", ((2, False), (2, True), (4, False), (4, True)))
def test_model_decode_capture_order_and_step_bound(sku, tp, sp):
    full, piecewise, eager = (
        _evaluate("qwen3-32b", sku, _DECODE4, tp=tp, sp=sp, capture=mode)
        for mode in ("full", "piecewise", "none")
    )
    for receipt in (full, piecewise, eager):
        _assert_step_conservation(receipt.summary, receipt.kernels)
    assert full.summary.step_span_us <= piecewise.summary.step_span_us <= eager.summary.step_span_us


def test_full_depth_piecewise_decode_retires_graph_descriptors():
    receipt = _evaluate("qwen3-32b", _A5_PR, _DECODE4, tp=4, sp=True, capture="piecewise", layers=None)
    rank_zero_segments = {row.capture_segment_key.value for row in receipt.kernels
                          if row.occurrence_key[2] == 0 and row.capture_segment_key.present}
    assert len(rank_zero_segments) > STARS_CREDITS_PER_DIE
    _assert_step_conservation(receipt.summary, receipt.kernels)


def _mc2_op(hw, *, combine=False, tier="d2d_intra_node", ranks=4, peer_bytes=4096):
    stage = "combine" if combine else "dispatch"
    arch = "arch35" if hw.soc_arch == "A5" else "arch22"
    symbol = (
        (symbols.MoeDistributeCombineV3 if combine else symbols.MoeDistributeDispatchV3)
        if arch == "arch35" else
        (symbols.MoeDistributeCombineV2 if combine else symbols.MoeDistributeDispatchV2)
    )
    spec = MoeDispatchKernelSpec(
        variant="mc2_combine" if combine else "mc2_dispatch",
        stage=stage, tokens=4, hidden_size=2048,
        native_peer_bytes=tuple(tuple(0 if peer == rank else peer_bytes for peer in range(ranks)) for rank in range(ranks)),
    )
    return _standalone(hw, "mc2_protocol", symbol, spec, tier=tier, ranks=ranks,
                       implementation=f"mc2_{stage}_{arch}")


@pytest.mark.parametrize("sku,tier,ranks", (
    *[(sku, "d2d_intra_node", 4) for sku in _SKUS],
    (_A3_9382, "d2d_intra_package", 2),
    (_A3_9382, "d2d_inter_node", 4),
))
@pytest.mark.parametrize("combine", (False, True))
def test_mc2_startup_is_nonzero_and_respects_capture(sku, tier, ranks, combine):
    hw = resolve_hardware_env(sku)
    op = _mc2_op(hw, combine=combine, tier=tier, ranks=ranks)
    hop = hw.fabric.value.tier(tier).value.latency_us
    captured = next(stage for stage in _lower(op, hw).source.stages if stage.stage_id == "peer_transfer")
    assert captured.latency_ms * 1000 > hop
    full, piecewise, eager = (_check_single_kernel_step(hw, replace(op, capture_mode=mode)) for mode in _CAPTURE_MODES)
    assert full.bound_type == piecewise.bound_type == eager.bound_type == "link"
    assert full.duration_us <= piecewise.duration_us + 1e-9 <= eager.duration_us + 2e-9
    if sku == _A5:
        blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier).value
        assert captured.latency_ms * 1000 == pytest.approx(blocked / 1000 + hop)
    if sku == _A3_9382 and tier == "d2d_intra_node" and not combine:
        # The steady-state DispatchV2 rows in real_a3_idle_dp_rank0.csv
        # cluster in the low-to-mid 40 us range.
        assert 42 <= full.duration_us <= 47


@pytest.mark.parametrize(("logical_cap", "port_cap", "rate"), (
    ("hccl", None, 142.5), ("link", 10e6, 10.0), ("hccl", 200e6, 142.5),
))
def test_mc2_fabric_port_caps_match_replay_service(logical_cap, port_cap, rate):
    hw = resolve_hardware_env(_A5)
    op = _mc2_op(hw, peer_bytes=4 * 1024**2)
    base = _lower(op, hw).source
    transfer = next(stage for stage in base.stages if stage.stage_id == "peer_transfer")
    (port_work,) = transfer.work.extended
    caps = (replace(transfer.caps[0], pipe=logical_cap),)
    if port_cap is not None:
        caps += (PipeCapTerm(port_work.port.engine_resource_name, port_cap),)
    transfer = replace(transfer, caps=caps)
    leaf = replace(base, stages=(transfer,), sync_edges=())
    expected = port_work.amount / (rate * 1000)
    assert expected > transfer.latency_ms * 1000
    assert _stage_times(hw, op, leaf)["link"] == pytest.approx(expected)
    submitted = submit_iteration_plan(_plan(hw, op), (op,), lambda _op, _hw: lower_leaf_program(leaf, hw))
    submitted.engine.advance()
    (ready, done, _), = submitted.events.values()
    assert (done.time - ready.time) * 1000 == pytest.approx(expected)


def test_mc2_tp_pipeline_starts_once_and_uses_blocked_capture_startup():
    hw = resolve_hardware_env(_A5)
    spec = MoeDispatchKernelSpec(variant="mc2_matmul_all_reduce", stage="mc2_gemm", internal_chunks=2,
                                 tokens=4, hidden_size=2048)
    op = _standalone(hw, "mc2_protocol", symbols.MatmulAllReduce, spec, implementation=spec.variant)
    op = replace(op, declared_work=ResourceWorkTerms(aic_flops=(("bf16", 1e6),), hccl_bytes=16_384))
    tier = op.hccl_group.value.fabric_tier
    hop = hw.fabric.value.tier(tier).value.latency_us
    blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier).value / 1000
    startup = hw.primitive_band("P18_hccl_collective_band", "startup_ns", mode=tier).value / 1000
    for mode, start in zip(_CAPTURE_MODES, (blocked, startup, startup), strict=True):
        call = replace(op, capture_mode=mode)
        stages = _lower(call, hw).source.stages
        transfers = [stage.latency_ms * 1000 for stage in stages if stage.work.extended]
        assert transfers == pytest.approx([start + hop, hop, hop, hop])
        _check_single_kernel_step(hw, call)


@pytest.mark.parametrize("implementation,symbol,mode", (
    ("cann_megamoe_fusion", "cann_megamoe_fusion", 2),
    ("dispatch_ffn_combine", "dispatch_ffn_combine", 1),
))
def test_fused_mc2_charges_startup_once_across_routed_windows(implementation, symbol, mode):
    hw = resolve_hardware_env(_A3_9382)
    env = hw.runtime_env.value
    hw = replace(hw, runtime_env=Slot.of(replace(
        env, installed_providers=env.installed_providers | {"cann_ops_transformer"},
    )))
    op = _mc2_op(hw)
    routing = RoutingRealizationContract("test", "balanced", 4, 4, 4, 0, 1, 16, 4, 4, (4,), 1, 4, 4, 1)
    spec = replace(op.spec, stage="fused_dispatch_ffn_combine", variant="dispatch_ffn_combine",
                   internal_chunks=3, intermediate_size=768, routing=Slot.of(routing),
                   native_combine_peer_bytes=op.spec.native_peer_bytes)
    op = replace(op, spec=spec, abi_binding=replace(
        op.abi_binding, implementation_id=implementation, aclnn_symbol=symbol, fused_mc2_mode=mode,
    ))
    hop = hw.fabric.value.tier(op.hccl_group.value.fabric_tier).value.latency_us
    for capture in _CAPTURE_MODES:
        stages = {stage.stage_id: stage for stage in _lower(replace(op, capture_mode=capture), hw).source.stages}
        assert stages["peer_transfer"].latency_ms * 1000 > 3 * hop
        assert stages["return_transfer"].latency_ms * 1000 == pytest.approx(3 * hop)


def _check_full_graph_link(row: EvaluatedKernelReceipt, low: float, high: float) -> None:
    assert row.capture_lineage.value.capture.effective_capture_mode == "aclgraph_full"
    assert row.bound_type == "link"
    assert low <= row.duration_us <= high
    assert 0 < row.l_star_us <= row.duration_us


def test_a3_attention_prefill_compulsory_floor_excludes_kv_reloads() -> None:
    receipt = _evaluate("qwen3-32b", _A3_9382, StepRequest("prefill", tokens=2048, scope="model"))
    kernels = tuple(row for row in receipt.kernels if row.occurrence_key[2] == 0)
    (attention,) = (row for row in kernels if row.family == "attention")
    assert attention.l2_hit_bytes > 3_000_000_000
    assert 180.0 <= attention.l_star_us <= 220.0
    assert attention.l_star_us <= attention.duration_us
    assert receipt.summary.l_star_step_us <= sum(row.l_star_us for row in kernels) + 1e-9


@pytest.mark.parametrize(("sku", "tp", "low", "high"), (
    (_A5, 4, 18.0, 32.0),
    (_A3_9382, 4, 11.0, 20.0),
    (_A3_9362, 4, 11.0, 20.0),
    (_A3_9382, 2, 11.0, 20.0),
    (_A3_9362, 2, 11.0, 20.0),
    (_A2, 4, 18.0, 32.0),
))
def test_allreduce_full_graph_decode_is_link_bound(sku: str, tp: int, low: float, high: float) -> None:
    receipt = _evaluate("qwen3-32b", sku, _DECODE4, tp=tp)
    rows = [row for row in receipt.kernels if row.family == "allreduce"]
    assert rows
    for row in rows:
        _check_full_graph_link(row, low, high)


def test_allreduce_prefill_keeps_wire_work_and_bounds_compulsory_traffic() -> None:
    request = StepRequest("prefill", tokens=1024, scope="model")
    receipt = _evaluate("qwen3-32b", _A3_9382, request, tp=4)
    rows = [row for row in receipt.kernels if row.family == "allreduce"]
    assert rows
    for row in rows:
        assert row.bound_type == "link"
        assert row.link_bytes > 0
        assert 0 < row.l_star_us <= row.duration_us


@pytest.mark.parametrize("sku", (_A5, _A3_9382))
def test_allgather_full_graph_decode_is_link_bound(sku: str) -> None:
    receipt = _evaluate("qwen3.5-27b", sku, _DECODE4, tp=4, sp=True)
    rows = [row for row in receipt.kernels if row.family == "allgather" and ".sp_gather" in row.occurrence_key[-1]]
    assert rows
    for row in rows:
        _check_full_graph_link(row, 9.0, 20.0)
    assert all(row.bound_type == "link" for row in receipt.kernels if row.family == "allgather")


def test_mc2_dispatch_and_combine_full_graph_use_device_startup() -> None:
    case = compose_case("qwen3-30b-a3b", _A5, options={
        "layers": 1, "graph_capture_mode": "full", "concurrency": 4,
        "prompt_tokens": 1024, "output_tokens": 8, "dp": 4, "ep": 4,
        "quant": "bf16", "moe_comm_mode": "always_mc2",
    })
    spine, _, _, plan = compile_origin_step(case, _DECODE4)
    receipt = evaluate_origin_step(spine, plan, _DECODE4, ReplayOptions())
    rows = [row for row in receipt.kernels if row.family == "mc2_protocol"]
    assert {row.aclnn_symbol for row in rows} == {symbols.MoeDistributeDispatchV3, symbols.MoeDistributeCombineV3}
    for row in rows:
        _check_full_graph_link(row, 10.0, 24.0)

    dispatch = next(op for op in dict(plan.kernels_by_rank)[0]
                    if op.abi_binding.aclnn_symbol == symbols.MoeDistributeDispatchV3)
    assert isinstance(dispatch.spec, MoeDispatchKernelSpec)
    hw = plan.hardware_env
    tier = hw.fabric.value.tier(dispatch.hccl_group.value.fabric_tier).value
    startup_ns = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier.tier).value
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value
    chunks = 3
    hierarchical = replace(dispatch, spec=replace(dispatch.spec, internal_chunks=chunks, mc2_comm_alg="hierarchy"))
    transfer = next(stage for stage in spine.lower_kernel(hierarchical, hw).source.stages
                    if stage.stage_id == "peer_transfer")
    assert transfer.latency_ms * 1000 == pytest.approx(
        startup_ns / 1000 + chunks * (2 * tier.latency_us + barrier_ns / 1000),
    )
