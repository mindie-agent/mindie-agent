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
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.modes import CommKind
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
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import FabricTier, ResourceKey
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureEligibility,
    RoutingRealizationContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    PipeCapTerm,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    LeafKernelSpec,
    MoeDispatchKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_enums import DeviceArch, ExecutorMode, KernelFamily, LaunchInterface
from mindie_agent.sim.ir.origin_receipt import (
    BoundType,
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.operators.collectives.leaf import CollectiveLeaf
from mindie_agent.sim.prediction.operators.mc2.leaf import Mc2PhysicsKernel
from mindie_agent.sim.prediction.runtime.host_submission import STARS_CREDITS_PER_DIE
from mindie_agent.sim.prediction.runtime.leaf_lowering import LoweredLeafProgram, lower_leaf_program
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest
from tests.sim._support.clean_step import compile_clean_step as compile_origin_step
from tests.sim._support.clean_step import compose_clean_case as compose_case
from tests.sim._support.clean_step import evaluate_clean_origin_step as evaluate_origin_step
from tests.sim._support.kernel_invocation import seal_kernel_probe
from tests.sim._support.modes import ObservedOp, PhysicalTier

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_A5_PR = "Ascend950PR_9579"
_SKUS = (_A5, _A5_PR, _A3_9382, _A3_9362, _A2)
_CAPTURE_MODES: tuple[Literal["aclgraph_full", "aclgraph_piecewise", "eager"], ...] = ("aclgraph_full", "aclgraph_piecewise", "eager")
_DECODE4 = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=1024, scope="model")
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
        "admission_mode": _PROBE,
        "layers": layers, "graph_capture_mode": capture, "concurrency": request.sequences,
        "prompt_tokens": request.context or request.tokens, "output_tokens": 8,
        "tp": tp, "dp": dp, "ep": ep, "sp": sp, "quant": quant, "moe_comm_mode": moe_comm_mode,
    })
    spine, _, _, plan = compile_origin_step(case, request)
    return evaluate_origin_step(spine, plan, request, ReplayOptions())


def _standalone(
    hw: ResolvedHardwareEnv, family: KernelFamily, symbol: str, spec: LeafKernelSpec, *,
    tier: FabricTier = "d2d_intra_node", ranks: int = 4, implementation: str | None = None,
) -> PhysicalKernelOp:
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


def _lower(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LoweredLeafProgram:
    builder = Mc2PhysicsKernel() if isinstance(op.spec, MoeDispatchKernelSpec) else CollectiveLeaf()
    return lower_leaf_program(builder.build_program(op, hw).bind_vector_service(dict(hw.vector_peaks_tflops)), hw)


def _plan(hw: ResolvedHardwareEnv, op: PhysicalKernelOp) -> PhysicalKernelPlan:
    plan = PhysicalKernelPlan("", hw, "test", "", ((0, (op,)),), (), ())
    return seal_kernel_probe(plan)


def _stage_times(
    hw: ResolvedHardwareEnv, op: PhysicalKernelOp, leaf: LeafExecutionProgram,
) -> dict[BoundType, float]:
    floors: dict[BoundType, float] = dict.fromkeys(("aic", "aiv", "hbm", "l2", "link", "launch"), 0.0)
    return _scheduled_pipe_times_us(op, leaf, hw, floors, op.hccl_group.value, "link")


def _assert_step_conservation(
    summary: StepSummaryMetrics, kernels: tuple[EvaluatedKernelReceipt, ...],
) -> None:
    assert 0 < summary.l_star_step_us <= summary.step_span_us
    rank_zero = sum(row.l_star_us for row in kernels if row.occurrence_key[2] == 0)
    assert summary.l_star_critical_path_us <= rank_zero + 1e-9
    assert summary.l_star_step_us == max(summary.l_star_critical_path_us, summary.l_star_resource_cut_us)
    assert summary.step_conservation_err_ns == 0
    if len(kernels) == 1:
        assert summary.l_star_step_us <= rank_zero + 1e-9


def _check_single_kernel_step(hw: ResolvedHardwareEnv, op: PhysicalKernelOp) -> EvaluatedKernelReceipt:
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
def test_missing_compulsory_hbm_floor_preserves_physical_dram(
    family: KernelFamily, spec: LeafKernelSpec,
) -> None:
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


def test_vector_norm_allreduce_uses_the_collective_hbm_floor() -> None:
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
def test_communicator_does_not_make_local_stages_link_work(
    family: KernelFamily, spec: LeafKernelSpec, stage: LeafStageSpec,
) -> None:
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


def test_copy_pipe_l2_hits_contribute_service_without_dram_bytes() -> None:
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
def test_collective_step_bound_and_capture_order(
    sku: str, tier: FabricTier, ranks: int, payload: int, collective: Literal["allreduce", "allgather", "reduce_scatter", "alltoall"], symbol: str,
) -> None:
    hw = resolve_hardware_env(sku)
    op = _standalone(hw, collective, symbol, CollectiveKernelSpec(collective=collective, payload_bytes=payload),
                     tier=tier, ranks=ranks)
    ops = tuple(replace(op, capture_mode=mode) for mode in _CAPTURE_MODES)
    full, piecewise, eager = (_check_single_kernel_step(hw, kernel) for kernel in ops)
    if hw.soc_arch == DeviceArch.A3.value and tier == PhysicalTier.D2D_INTRA_PACKAGE.value and collective == CommKind.ALLREDUCE.value:
        # Two-shot AIV uses P blocks when captured and 2P in eager. Both
        # paths wait for two last-byte arrivals with identical startup.
        programs = [_lower(kernel, hw).source for kernel in ops]
        assert full.duration_us == piecewise.duration_us >= eager.duration_us
        assert len({tuple(s.latency_ms for s in p.stages) for p in programs}) == 1
        for program, units in zip(programs, (ranks, ranks, 2 * ranks), strict=True):
            assert program.total_work.hccl_bytes == 2 * (ranks - 1) * payload // ranks
            wire = [s for s in program.stages if s.stage_role is StageRole.WIRE_EXCHANGE]
            assert len(wire) == 2
            assert {len(p.units) for s in wire for p in s.placement} == {units}
            assert sum(s.stage_role is StageRole.PEER_ARRIVAL for s in program.stages) == 2
    else:
        assert full.duration_us <= piecewise.duration_us + 1e-9 <= eager.duration_us + 2e-9
    if collective in {"allreduce", "allgather"}:
        assert full.bound_type == piecewise.bound_type == eager.bound_type == "link"


def test_step_fabric_cut_sums_compulsory_service_by_rank_and_tier() -> None:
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
def test_model_decode_capture_reduces_host_dispatch_and_preserves_step_bound(
    sku: str, tp: int, sp: bool,
) -> None:
    full, piecewise, eager = (
        _evaluate("qwen3-32b", sku, _DECODE4, tp=tp, sp=sp, capture=mode)
        for mode in ("full", "piecewise", "none")
    )
    for receipt in (full, piecewise, eager):
        _assert_step_conservation(receipt.summary, receipt.kernels)
    if eager.hardware_env.dispatch_envelope.present:
        # Capturing more calls eliminates host launches. STARS work can
        # still differ by one graph issue at a segment boundary.
        segments = [len({k.capture_segment_key.value for k in receipt.kernels
                         if k.occurrence_key[2] == 0 and k.capture_segment_key.present})
                    for receipt in (full, piecewise, eager)]
        assert 0 < segments[0] <= segments[1] and segments[2] == 0
        assert 0 < full.summary.host_dispatch_work_us <= piecewise.summary.host_dispatch_work_us
        assert piecewise.summary.host_dispatch_work_us < eager.summary.host_dispatch_work_us
        for receipt in (full, piecewise, eager):
            observed = receipt.summary.obs_wall.value
            env = receipt.hardware_env.dispatch_envelope.value
            # A2 supplies an eager issue interval but no graph-task rate.
            if receipt is eager or env.graph_task_issue_ms:
                assert observed.stars_issue_service_ns > 0
            else:
                assert not receipt.hardware_env.primitive_band(
                    "P15_rts_stars", "aclgraph_replay_issue_ns",
                ).found
            assert observed.host_dispatch_work_exposed_ns <= observed.host_dispatch_work_ns
    else:
        # Without a calibrated dispatch envelope, capture can still pay
        # device-side issue costs and cannot claim host submission savings.
        assert len({receipt.summary.l_star_resource_cut_us for receipt in (full, piecewise, eager)}) == 1
        assert all(receipt.summary.host_dispatch_work_us == 0 for receipt in (full, piecewise, eager))


@pytest.mark.case_timeout(90)
def test_full_depth_piecewise_decode_retires_graph_descriptors() -> None:
    receipt = _evaluate("qwen3-32b", _A5_PR, _DECODE4, tp=4, sp=True, capture="piecewise", layers=None)
    rank_zero_segments = {row.capture_segment_key.value for row in receipt.kernels
                          if row.occurrence_key[2] == 0 and row.capture_segment_key.present}
    assert len(rank_zero_segments) > STARS_CREDITS_PER_DIE
    _assert_step_conservation(receipt.summary, receipt.kernels)


def _mc2_op(
    hw: ResolvedHardwareEnv, *, combine: bool = False, tier: FabricTier = "d2d_intra_node",
    ranks: int = 4, peer_bytes: int = 4096,
) -> PhysicalKernelOp:
    stage: Literal["combine", "dispatch"] = "combine" if combine else "dispatch"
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
def test_mc2_startup_is_nonzero_and_respects_capture(
    sku: str, tier: FabricTier, ranks: int, combine: bool,
) -> None:
    hw = resolve_hardware_env(sku)
    op = _mc2_op(hw, combine=combine, tier=tier, ranks=ranks)
    hop = hw.fabric.value.tier(tier).value.latency_us
    source = _lower(op, hw).source
    captured = next(stage for stage in source.stages if stage.stage_id == "peer_transfer.exchange")
    rendezvous = next(stage for stage in source.stages if stage.stage_id in {"aiv_rendezvous", "wire_startup"})
    assert rendezvous.latency_ms > 0
    assert (rendezvous.latency_ms + captured.latency_ms) * 1000 > hop
    ports = [term.fabric.value.port for term in captured.work.extended if term.fabric.present]
    assert ports and {port.direction for port in ports} == {"tx", "rx"}
    full, piecewise, eager = (_check_single_kernel_step(hw, replace(op, capture_mode=mode)) for mode in _CAPTURE_MODES)
    assert full.bound_type == piecewise.bound_type == eager.bound_type == "link"
    assert full.duration_us <= piecewise.duration_us + 1e-9 <= eager.duration_us + 2e-9
    if sku == _A5:
        assert hw.runtime_env.value.hccl_op_expansion_mode == "CCU_SCHED"
        blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier).value / 1000
        aiv_bar = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / 1000
        status_sync = hw.primitive_band("P19_direct_peer_window", "status_sync_ns").value / 1000
        assert status_sync == pytest.approx(2.064435547, rel=1e-4)
        status_extra = status_sync if not combine else 0.0
        assert rendezvous.latency_ms * 1000 == pytest.approx(blocked + aiv_bar)
        assert captured.latency_ms * 1000 == pytest.approx(hop + status_extra)
        assert (rendezvous.latency_ms + captured.latency_ms) * 1000 == pytest.approx(
            blocked + aiv_bar + hop + status_extra
        )
        # Payload time occupies the ports with HBM. It is not a second
        # flight latency term on the same transfer.
        assert captured.coupled
        assert any(c.pipe_name == "hccl" and c.max_rate > 0 for c in captured.caps)


@pytest.mark.parametrize(("logical_cap", "port_cap", "rate"), (
    ("hccl", None, 100.0), ("link", 10e6, 10.0), ("hccl", 200e6, 100.0),
))
def test_mc2_fabric_port_caps_match_replay_service(
    logical_cap: Literal["hccl", "link"], port_cap: float | None, rate: float,
) -> None:
    # Verify directional per_port tx/rx PipeCapTerm replay agreement on A3 HCCS.
    hw = resolve_hardware_env(_A3_9382)
    op = _mc2_op(hw, peer_bytes=4 * 1024**2)
    base = _lower(op, hw).source
    transfer = next(stage for stage in base.stages if stage.stage_id == "peer_transfer.exchange")
    tx_terms = [term for term in transfer.work.extended if term.fabric.present and term.fabric.value.port.direction == "tx"]
    rx_terms = [term for term in transfer.work.extended if term.fabric.present and term.fabric.value.port.direction == "rx"]
    assert len(tx_terms) == 1 and len(rx_terms) == 1
    caps: tuple[PipeCapTerm, ...] = (PipeCapTerm(logical_cap, 100.0e6, rate_scope="chip_total"),)
    if port_cap is not None:
        caps += tuple(
            PipeCapTerm(ResourceKey(term.fabric.value.port.engine_resource_name), port_cap)
            for term in (*tx_terms, *rx_terms)
        )
    isolated = replace(transfer, caps=caps, latency_ms=0.0, latency_from_first_service=False,
                       work=ResourceWorkTerms(extended=transfer.work.extended))
    leaf = replace(base, stages=(isolated,), sync_edges=())
    expected = tx_terms[0].amount / (rate * 1000)
    assert _stage_times(hw, op, leaf)["link"] == pytest.approx(expected)
    submitted = submit_iteration_plan(_plan(hw, op), (op,), lambda _op, _hw: lower_leaf_program(leaf, hw))
    submitted.engine.advance()
    (ready, done, _), = submitted.events.values()
    assert ready.time is not None and done.time is not None
    assert (done.time - ready.time) * 1000 == pytest.approx(expected)

    # Also verify A5 per_pair directional tx/rx ports match Engine service directly.
    hw_a5 = resolve_hardware_env(_A5)
    op_a5 = _mc2_op(hw_a5, peer_bytes=4 * 1024**2)
    base_a5 = _lower(op_a5, hw_a5).source
    tr_a5 = next(stage for stage in base_a5.stages if stage.stage_id == "peer_transfer.exchange")
    a5_tx = [term for term in tr_a5.work.extended if term.fabric.present and term.fabric.value.port.direction == "tx"]
    a5_rx = [term for term in tr_a5.work.extended if term.fabric.present and term.fabric.value.port.direction == "rx"]
    assert len(a5_tx) == 3 and len(a5_rx) == 3
    iso_a5 = replace(tr_a5, caps=(), latency_ms=0.0, latency_from_first_service=False,
                     work=ResourceWorkTerms(extended=tr_a5.work.extended))
    leaf_a5 = replace(base_a5, stages=(iso_a5,), sync_edges=())
    sub_a5 = submit_iteration_plan(_plan(hw_a5, op_a5), (op_a5,), lambda _op, _hw: lower_leaf_program(leaf_a5, hw_a5))
    sub_a5.engine.advance()
    (ready_a5, done_a5, _), = sub_a5.events.values()
    assert ready_a5.time is not None and done_a5.time is not None
    assert (done_a5.time - ready_a5.time) * 1000 == pytest.approx(_stage_times(hw_a5, op_a5, leaf_a5)["link"])


def test_mc2_tp_pipeline_starts_once_and_uses_blocked_capture_startup() -> None:
    hw = resolve_hardware_env(_A5)
    spec = MoeDispatchKernelSpec(variant="mc2_matmul_all_reduce", stage="mc2_gemm", internal_chunks=2,
                                 tokens=4, hidden_size=2048)
    op = _standalone(hw, "mc2_protocol", symbols.MatmulAllReduce, spec, implementation=spec.variant)
    op = replace(
        op,
        abi_binding=replace(op.abi_binding, hccl_expansion_mode=Slot.of("AIV")),
        input_ports=(
            TensorPortContract("x1", "ND", DTypeCode.BF16, (4, 512), (4, 512), 4096, 4096),
            TensorPortContract("x2", "ND", DTypeCode.BF16, (512, 2048), (512, 2048), 2 * 512 * 2048, 2 * 512 * 2048),
        ),
        output_ports=(
            TensorPortContract("y", "ND", DTypeCode.BF16, (4, 2048), (4, 2048), 16_384, 16_384),
        ),
    )
    tier = op.hccl_group.value.fabric_tier
    hop = hw.fabric.value.tier(tier).value.latency_us
    blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier).value / 1000
    startup = hw.primitive_band("P18_hccl_collective_band", "startup_ns", mode=tier).value / 1000
    aiv_bar = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / 1000
    for mode, start in zip(_CAPTURE_MODES, (blocked, startup, startup), strict=True):
        call = replace(op, capture_mode=mode)
        stages = _lower(call, hw).source.stages
        transfers = [stage for stage in stages if stage.work.extended]
        assert len(transfers) == 2
        assert transfers[0].latency_ms * 1000 > start + aiv_bar + 2 * hop
        assert transfers[1].latency_ms * 1000 < transfers[0].latency_ms * 1000
        assert transfers[1].latency_ms * 1000 > 2 * hop
        for st in transfers:
            ports = [term.fabric.value.port for term in st.work.extended if term.fabric.present]
            assert ports and {port.direction for port in ports} == {"tx", "rx"}
        _check_single_kernel_step(hw, call)


@pytest.mark.parametrize("implementation,symbol,mode", (
    ("cann_megamoe_fusion", "cann_megamoe_fusion", 2),
    ("dispatch_ffn_combine", "dispatch_ffn_combine", 1),
))
def test_fused_mc2_charges_startup_once_across_routed_windows(
    implementation: str, symbol: str, mode: Literal[1, 2],
) -> None:
    hw = resolve_hardware_env(_A3_9382)
    env = hw.runtime_env.value
    hw = replace(hw, runtime_env=Slot.of(replace(
        env, installed_providers=env.installed_providers | {"cann_ops_transformer"},
    )))
    op = _mc2_op(hw)
    routing = RoutingRealizationContract("test", "balanced", 4, 4, 4, 0, 1, 16, 4, 4, (4,), 1, 4, 4, 1)
    assert isinstance(op.spec, MoeDispatchKernelSpec)
    spec = replace(op.spec, stage="fused_dispatch_ffn_combine", variant="dispatch_ffn_combine",
                   internal_chunks=3, intermediate_size=768, routing=Slot.of(routing),
                   native_combine_peer_bytes=op.spec.native_peer_bytes)
    weights = tuple(
        TensorPortContract(name, "ND", DTypeCode.BF16, shape, shape, 2 * prod(shape), 2 * prod(shape))
        for name, shape in (("weight1", (1536, 2048)), ("weight2", (2048, 768)))
    )
    op = replace(op, spec=spec, input_ports=weights, abi_binding=replace(
        op.abi_binding, implementation_id=implementation, aclnn_symbol=symbol, fused_mc2_mode=mode,
    ))
    hop = hw.fabric.value.tier(op.hccl_group.value.fabric_tier).value.latency_us
    for capture in _CAPTURE_MODES:
        stages = {stage.stage_id: stage for stage in _lower(replace(op, capture_mode=capture), hw).source.stages}
        disp = [stages[f"dispatch_{w}"] for w in range(3)]
        comb = [stages[f"combine_{w}"] for w in range(3)]
        assert stages["dispatch_0_rendezvous"].latency_ms * 1000 > hop
        assert stages["combine_0_rendezvous"].latency_ms * 1000 > hop
        assert not any(
            f"dispatch_{w}_rendezvous" in stages or f"combine_{w}_rendezvous" in stages for w in (1, 2)
        )
        assert [st.latency_ms * 1000 for st in (*disp, *comb)] == pytest.approx([hop] * 6)
        for st in (*disp, *comb):
            assert st.coupled and any(c.pipe_name == "hccl" and c.max_rate > 0 for c in st.caps)
            ports = [term.fabric.value.port for term in st.work.extended if term.fabric.present]
            assert ports and {port.direction for port in ports} == {"tx", "rx"}


def _check_full_graph_link(row: EvaluatedKernelReceipt, low: float, high: float) -> None:
    assert row.capture_lineage.value.capture.effective_capture_mode == "aclgraph_full"
    assert row.bound_type == "link"
    assert low <= row.duration_us <= high
    assert 0 < row.l_star_us <= row.duration_us


def test_a3_attention_prefill_compulsory_floor_excludes_kv_reloads() -> None:
    receipt = _evaluate("qwen3-32b", _A3_9382, StepRequest("prefill", admission_mode=_PROBE, tokens=2048, scope="model"))
    kernels = tuple(row for row in receipt.kernels if row.occurrence_key[2] == 0)
    (attention,) = (row for row in kernels if row.family == "gqa")
    assert attention.l2_hit_bytes > 3_000_000_000
    assert 180.0 <= attention.l_star_us <= 220.0
    assert attention.l_star_us <= attention.duration_us
    assert receipt.summary.l_star_step_us <= sum(row.l_star_us for row in kernels) + 1e-9


@pytest.mark.parametrize(("sku", "tp", "one_shot"), (
    (_A5, 4, False),
    (_A3_9382, 4, True),
    (_A3_9362, 4, True),
    (_A3_9382, 2, True),
    (_A3_9362, 2, True),
    (_A2, 4, False),
))
def test_allreduce_full_graph_decode_is_link_bound(sku: str, tp: int, one_shot: bool) -> None:
    receipt = _evaluate("qwen3-32b", sku, _DECODE4, tp=tp)
    rows = [row for row in receipt.kernels if row.family == "allreduce"]
    assert rows
    # AIV one-shot sends the full activation to each peer. Two phases
    # transmit one shard per peer each for reduce-scatter and all-gather.
    payload = 4 * 5120 * 2
    expected = payload * (tp - 1) if one_shot else 2 * (payload // tp) * (tp - 1)
    for row in rows:
        assert row.capture_lineage.value.capture.effective_capture_mode == "aclgraph_full"
        assert row.bound_type == "link" and row.link_bytes == expected
        assert 0 < row.l_star_us <= row.duration_us


def test_allreduce_prefill_keeps_wire_work_and_bounds_compulsory_traffic() -> None:
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=1024, scope="model")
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
    rows = [
        row for row in receipt.kernels
        if row.family == "allgather" and ".sp_" in row.occurrence_key[-1] and row.occurrence_key[-1].endswith("_allgather")
    ]
    assert rows
    for row in rows:
        _check_full_graph_link(row, 9.0, 20.0)
    assert all(row.bound_type == "link" for row in receipt.kernels if row.family == "allgather")


def test_mc2_dispatch_and_combine_full_graph_use_device_startup() -> None:
    case = compose_case("qwen3-30b-a3b", _A5, options={
        "admission_mode": _PROBE,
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
    assert hw.runtime_env.value.hccl_op_expansion_mode == ExecutorMode.AI_CPU.value
    for op in dict(plan.kernels_by_rank)[0]:
        if op.family == ObservedOp.MC2_PROTOCOL.value:
            assert op.abi_binding.launch_path == LaunchInterface.CANN.value
            assert spine.lower_kernel(op, hw).source.total_work.aicpu_ms == 0
    tier = hw.fabric.value.tier(dispatch.hccl_group.value.fabric_tier).value
    startup_ns = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier.tier).value
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value
    chunks = 3
    hierarchical = replace(dispatch, spec=replace(dispatch.spec, internal_chunks=chunks, mc2_comm_alg="hierarchy"))
    hier_stages = spine.lower_kernel(hierarchical, hw).source.stages
    transfers = [
        stage for stage in hier_stages
        if stage.stage_id.startswith("peer_transfer") and stage.work.extended
    ]
    assert len(transfers) == 2 * chunks
    rendezvous_us = sum(
        stage.latency_ms * 1000 for stage in hier_stages if stage.stage_id in {"aiv_rendezvous", "wire_startup"}
    )
    total_transfer_us = rendezvous_us + sum(stage.latency_ms * 1000 for stage in transfers)
    assert total_transfer_us > startup_ns / 1000 + chunks * (2 * tier.latency_us + barrier_ns / 1000)
    for st in transfers:
        ports = [term.fabric.value.port for term in st.work.extended if term.fabric.present]
        assert ports and {port.direction for port in ports} == {"tx", "rx"}
