# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact operand admission and physical upper-supply regressions for Wave 5D1-W1."""

from collections import Counter, deque
from dataclasses import replace
from itertools import pairwise

import pytest
from _support.kernel_invocation import seal_kernel_probe
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.core.memo_scope import memoized_operation
from mindie_agent.sim.hub.evaluator import (
    _bind_l2_reads,
    _residency_access,
    build_typed_replay,
    lower_physical_kernel,
    submit_iteration_plan,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.roofline import (
    SettledAccessService,
    dram_service,
    kernel_roofline,
    step_roofline,
)
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    FabricPortKey,
    L2AccessIdentity,
    PortName,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    FabricPortWork,
    LeafStageSpec,
    LowerBoundFloor,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import (
    CollectiveKernelSpec,
    GroupedMatrixParams,
    MatrixKernelSpec,
    RotaryParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.origin_receipt import StepSummaryMetrics
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.collectives.leaf import CollectiveLeaf
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GroupedMoeKernel
from mindie_agent.sim.prediction.operators.rotary.common import PRECOMPUTE_ABI, RotaryPhysics
from mindie_agent.sim.prediction.operators.vector import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.program.primitive_lowering import lower_primitive
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay, load_primitives
from mindie_agent.sim.schema.common import ModelingError
from tests.sim.spec_oracle.oracles import oracle_l2_access_sequence

pytestmark = pytest.mark.tier0

_SKU = "Ascend950DT_9582"
_RTT_MS = 0.004


def _hardware():
    hw = resolve_hardware_env(_SKU)
    arch = replace(hw.microarch.value, l2_sector_bytes=64, hbm_burst_granule_bytes=64)
    return replace(hw, microarch=Slot.of(arch))


def _port(name, size, producer=""):
    return TensorPortContract(name, "ND", DTypeCode.INT8, (size,), (size,), size, size,
                              producer_op_id=producer, producer_port_name="out" if producer else "")


def _op(name="vector", *, family="tensor_copy", impl="vec", symbol="Add", spec=None, inputs=(), outputs=()):
    return PhysicalKernelOp(
        (0, 0, 0, name), (name,), family,
        ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT),
        (), (), spec if spec is not None else VectorNormKernelSpec(variant="tensor_move", rows=1, width=512),
        0, EMPTY_SLOT, 0, "eager", (), (), input_ports=inputs, output_ports=outputs,
    )


def _source(op, hw, stages, work=None, edges=()):
    leaf = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
    return replace(leaf, execution_kind="dag", stages=stages, tile_waves=(), sync_edges=edges,
                   floor=LowerBoundFloor(), total_work=work or ResourceWorkTerms())


def _plan(hw, *ops):
    plan = PhysicalKernelPlan("logical", hw, "fixture", "rewrite", ((0, ops),), (), ())
    return seal_kernel_probe(plan)


def _read(stage, size, *, identity=EMPTY_SLOT, port=EMPTY_SLOT, hit=0, on_copy=False):
    return LeafStageSpec(stage, hbm_accesses=(DirectionalHbmAccess(
        0, "read", size, size, hit, size - hit, 64, size - hit, "mte2_aiv",
        l2_hits_on_copy_pipe=on_copy, operand_port=port, access_identity=identity,
    ),))


def _identity(offset, size=64, *, version=0, alloc="allocation"):
    return Slot.of(L2AccessIdentity(0, PortName("operand"), alloc, offset, offset + size, version))


def _overlay(hw, rates=(), *, hbm=EMPTY_SLOT):
    overlay = CalibratedRateOverlay(hw.canonical_sku, "fixture", "spec", rates,
                                    hbm_read_bytes_per_s=hbm, hbm_write_bytes_per_s=hbm)
    return replace(hw, rate_overlay=Slot.of(overlay))


@pytest.mark.parametrize(("physical_gbps", "floor_ps"), ((5530, 181), (6758.4, 148)))
def test_fixpipe_uses_physical_upper_supply(physical_gbps, floor_ps):
    hw = _hardware()
    arch = hw.microarch.value
    if physical_gbps == 5530:
        arch = replace(arch, pipe_rate_entries=tuple(
            replace(entry, rate_per_s=physical_gbps * 1e9) if entry.pipe.value == "fixpipe" else entry
            for entry in arch.pipe_rate_entries
        ), pipe_rate_scope_entries=tuple(
            replace(entry, scope="chip_total") if entry.pipe.value == "fixpipe" else entry
            for entry in arch.pipe_rate_scope_entries
        ))
    hw = _overlay(replace(hw, microarch=Slot.of(arch)), (("fixpipe", 50e9),))
    op = _op()
    work = ResourceWorkTerms(fixpipe_bytes=1000)
    leaf = _source(op, hw, (LeafStageSpec("fixpipe", work),), work)
    row, _ = kernel_roofline(op, hw, 0, 0.010, Slot.of(leaf))
    assert round(row.l_star_us * 1e6) == floor_ps
    with pytest.raises(ModelingError, match="law1_kernel_conservation_violated"):
        kernel_roofline(op, hw, 0, 0.00001, Slot.of(leaf))


def test_slow_hbm_l2_and_vector_overlays_preserve_physical_floor():
    hw = _hardware()
    pipe = "ub_read_bytes"
    hot = _read("warm", 1024, hit=1024)
    cold = _read("cold", 1024)
    op = _op()
    work = ResourceWorkTerms(extended=(PipeWorkTerm(pipe, 1024, "bytes"),))
    slow = _overlay(hw, (("l2", 1e9), (pipe, 1e9)), hbm=Slot.of(1e9))
    for stage, expected_reads in ((hot, 0), (cold, 1024)):
        leaf = _source(op, hw, (stage,), work)
        nominal, _ = kernel_roofline(op, hw, 0, 0.010, Slot.of(leaf))
        measured, compulsory = kernel_roofline(op, slow, 0, 0.010, Slot.of(leaf))
        assert measured.l_star_us == pytest.approx(nominal.l_star_us)
        assert compulsory.dram.read_bytes == expected_reads
        assert measured.l2_hit_bytes == 1024 - expected_reads
        assert (measured.read_mbu > nominal.read_mbu) is bool(expected_reads)


@pytest.mark.parametrize("shared_port", (False, True))
def test_fabric_resource_cut_groups_distinct_ports(shared_port):
    hw = _hardware()
    first = FabricPortKey("switch_rail", 0, "rail0", "tx")
    second = first if shared_port else FabricPortKey("switch_rail", 0, "rail1", "tx")
    rows, demands = [], []
    for number, work in enumerate((
        ResourceWorkTerms(extended=(fabric_pipe_work("hccl_tx", 1000, first, 1e6),)),
        ResourceWorkTerms(fabric_work=(FabricPortWork(second, "hccl_tx", 1000, explicit_bytes_per_ms=(1e6,)),)),
    )):
        op = _op(str(number))
        leaf = _source(op, hw, (LeafStageSpec("wire", work),), work)
        row, demand = kernel_roofline(op, hw, 0, 1, Slot.of(leaf))
        rows.append(row)
        demands.append(demand)
    summary = StepSummaryMetrics(2, 0, 0, 0, 0, 0, 1, Metric.unobserved(), Metric.unobserved(), 0, 0)
    step = step_roofline(summary, tuple(rows), hw, scalar_ranks=frozenset(),
                         critical_path_us=1, kernel_work=Slot.of(tuple(demands)))
    assert step.l_star_resource_cut_us == (2 if shared_port else 1)


@pytest.mark.parametrize("sku", ("Ascend910_9382", _SKU))
@pytest.mark.parametrize(("collective", "symbol"), (("allgather", "HcclAllGather"), ("alltoall", "HcclAlltoAll")))
def test_two_rail_collective_respects_fabric_conservation(sku, collective, symbol):
    hw = resolve_hardware_env(sku)
    fabric = hw.fabric.value
    tier = replace(fabric.tier("d2d_intra_node").value, rails=2)
    hw = replace(hw, fabric=Slot.of(replace(fabric, tiers=tuple(
        tier if item.tier == tier.tier else item for item in fabric.tiers
    ))))
    ranks = (0, 1, 2, 3)
    group = HcclCommGroup("tp:two_rails", ranks, "HCCS", fabric_tier=tier.tier, link_semantics=tier.semantics,
                          effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)))
    op = _op(collective, family=collective, impl=collective, symbol=symbol,
             spec=CollectiveKernelSpec(collective=collective, payload_bytes=64 * 1024**2))
    op = replace(
        op, hccl_group=Slot.of(group), capture_mode="aclgraph_full",
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
        abi_binding=replace(op.abi_binding, launch_path="hccl",
                            hccl_expansion_mode=Slot.of("CCU_SCHED" if hw.soc_arch == "A5" else "AIV")),
    )

    def lower(kernel, hardware):
        source = CollectiveLeaf().build_program(kernel, hardware)
        return lower_leaf_program(source.bind_vector_service(dict(hardware.vector_peaks_tflops)), hardware)

    replay = build_typed_replay(_plan(hw, op), (op,), lower)
    row, = replay.kernels
    work, = replay.kernel_work
    assert work.fabric_tier == tier.tier
    assert 0 < work.compulsory_link_us <= row.l_star_us <= row.duration_us
    if tier.semantics == "per_pair":
        # Full-duplex pair links carry one independent shard on each rail
        # in each direction. TX and RX must not serialize on one port.
        per_direction = 64 * 1024**2 / len(ranks)
        expected_us = per_direction / (tier.physical_peak_gbps * tier.rails * 1000)
        assert work.compulsory_link_us == pytest.approx(expected_us)
        assert Counter(port.direction for port, _ in work.fabric_port_us) == {
            "tx": len(ranks) - 1, "rx": len(ranks) - 1,
        }
        assert all(service == pytest.approx(expected_us) for _, service in work.fabric_port_us)


@pytest.mark.parametrize("transport_cut", (0.0, 0.25, 1.5))
def test_scalar_transport_cut_supplies_kernel_and_step_bounds(transport_cut):
    hw = _hardware()
    op = _op()
    port = FabricPortKey("switch_rail", 0, "rail0", "tx")
    work = ResourceWorkTerms(extended=(fabric_pipe_work("hccl_tx", 1000, port, 1e6),))
    leaf = _source(op, hw, (LeafStageSpec("wire", work),), work)
    row, demand = kernel_roofline(op, hw, 0, 2, Slot.of(leaf), transport_cut_us=Slot.of(transport_cut))
    summary = StepSummaryMetrics(2, 0, 0, 0, 0, 0, 1, Metric.unobserved(), Metric.unobserved(), 0, 0)
    step = step_roofline(summary, (row,), hw, scalar_ranks=frozenset(),
                         critical_path_us=transport_cut, kernel_work=Slot.of((demand,)))
    assert step.l_star_resource_cut_us == demand.compulsory_link_us == row.l_star_us == transport_cut


def test_serial_binding_uses_ports_and_exact_repeated_slices():
    hw = _hardware()
    x, y = _port("x", 1024, "a"), _port("y", 1024, "b")
    op = _op(inputs=(x, y))

    def bind(leaf, ports):
        view = AdmissionMemoryView({0: 8192})
        users = Counter()
        for name, size in ports:
            backing = f"0:0:{name}:out"
            _residency_access(view, 0, backing, size, sector_bytes=64, pipe="mte2_aiv")
            users[0, backing] += 1
        return _bind_l2_reads(op, leaf, hw, Slot.of(view), users, {})

    leaf = _source(op, hw, (_read("x", 1024), _read("y", 1024), _read("scratch", 1024)))
    service = dram_service(bind(leaf, (("a", 1024), ("b", 1024))))
    assert (service.l2_hit_bytes, service.read_bytes) == (2048, 1024)
    assert [access.hit_bytes for stage, _ in bind(leaf, (("a", 1024), ("b", 1024))).stage_runs()
            for access in stage.hbm_accesses] == [1024, 1024, 0]

    wave = TileWaveSpec(0, (0,), (WavePhaseSpec("half", (_read("x", 64),), repeat_count=2),))
    source = replace(leaf, execution_kind="periodic_waves", stages=(), tile_waves=(wave,))
    result = bind(source, (("a", 64),))
    service = dram_service(result)
    assert (service.l2_hit_bytes, service.read_bytes) == (64, 64)
    assert [(access.hit_bytes, repeat) for stage, repeat in result.stage_runs()
            for access in stage.hbm_accesses] == [(64, 1), (0, 1)]


def test_same_sector_subsector_reads_match_oracle():
    hw = _hardware()
    ops = _op("first"), _op("second")

    def lower(kernel, hardware):
        name = kernel.occurrence_key[-1]
        stage = _read(name, 32, identity=_identity(0 if name == "first" else 32, 32))
        return lower_leaf_program(_source(kernel, hardware, (stage,)), hardware)

    replay = build_typed_replay(_plan(hw, *ops), ops, lower)
    assert [(row.l2_hit_bytes, row.hbm_read_bytes) for row in replay.kernels] == [(0, 64), (32, 0)]
    oracle = oracle_l2_access_sequence(64, [((0, "allocation", 0, 32, 0), 32),
                                            ((0, "allocation", 32, 64, 0), 32)])
    assert (sum(row.l2_hit_bytes for row in replay.kernels),
            sum(row.hbm_read_bytes for row in replay.kernels)) == oracle == (32, 64)


def test_public_replay_charges_rtt_on_first_blocking_miss(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    ops = tuple(_op(name) for name in ("cold", "same_address", "mixed", "all_warm", "other_version"))
    spans = {
        "cold": (("first", 0, 0),),
        "same_address": (("first", 0, 0),),
        "mixed": (("first", 0, 0), ("second", 64, 0), ("third", 128, 0)),
        "all_warm": (("first", 0, 0), ("second", 64, 0), ("third", 128, 0)),
        "other_version": (("first", 0, 1),),
    }

    def lower(op, hardware):
        stages = tuple(_read(name, 64, identity=_identity(offset, version=version))
                       for name, offset, version in spans[op.occurrence_key[-1]])
        source = _source(op, hardware, stages,
                         edges=tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)))
        leaf = lower_leaf_program(source, hardware)
        return replace(leaf, buses=tuple(replace(bus, cold_read_rtt_ms=_RTT_MS) for bus in leaf.buses))

    plan = _plan(hw, *ops)
    replay = build_typed_replay(plan, ops, lower)
    assert [(row.l2_hit_bytes, row.hbm_read_bytes) for row in replay.kernels] == [
        (0, 64), (64, 0), (64, 128), (192, 0), (0, 64),
    ]
    iteration = submit_iteration_plan(plan, ops, lower)
    engine = iteration.engine
    try:
        engine.trace = deque(maxlen=128)
        engine.advance()
        rtts = [row for row in engine.trace if row["task"].endswith(":cold_read_rtt")]
        expected = (("cold", "first"), ("mixed", "second"), ("other_version", "first"))
        for row, (op, stage) in zip(rtts, expected, strict=True):
            task_path = row["task"].split(":")
            assert op in task_path and stage in task_path
        assert [row["end_ms"] - row["start_ms"] for row in rtts] == pytest.approx([_RTT_MS] * 3)
    finally:
        engine.close()


@memoized_operation
def test_stage_attribution_uses_settled_service_and_current_rates():
    hw = _overlay(_hardware(), (("mte2_aiv", 1e9), ("l2", 1e9)))
    faster_l2 = _overlay(hw, (("mte2_aiv", 1e9), ("l2", 4e9)))
    op = _op()
    stage = _read("addressed", 1024)
    source = Slot.of(_source(op, hw, (stage,)))
    service = SettledAccessService(executions=1)
    settled = {(id(stage), id(stage.hbm_accesses[0])): service}

    def bound(hardware, hits):
        service.l2_hit_bytes = hits
        service.dram_bytes = service.miss_copy_bytes = 1024 - hits
        row, _ = kernel_roofline(op, hardware, 0, 1.024, source, settled_accesses=settled)
        return row.bound_type

    assert bound(hw, 0) == "hbm"
    assert bound(hw, 1024) == "l2"
    assert bound(hw, 640) == "l2"
    assert bound(faster_l2, 640) == "hbm"
    assert bound(hw, 0) == "hbm"


@pytest.mark.parametrize("on_copy", (False, True))
def test_copy_pipe_and_shared_l2_agree_with_roofline(on_copy):
    hw = _overlay(_hardware(), (("mte2_aiv", 1e9), ("l2", 1e9)))
    op = _op()

    def lower(kernel, hardware):
        source = _source(kernel, hardware, (_read("warm", 1024, hit=1024, on_copy=on_copy),))
        return lower_leaf_program(source, hardware)

    iteration = submit_iteration_plan(_plan(hw, op), (op,), lower)
    engine = iteration.engine
    try:
        engine.advance()
        assert engine.serviced["die:0:mte2_aiv"] == 1024
        assert engine.serviced.get("die:0:l2", 0.0) == (0 if on_copy else 1024)
        source = iteration.events[0, "vector"][2]
        row, compulsory = kernel_roofline(op, hw, 0, 1.024, Slot.of(source))
        assert row.bound_type == ("hbm" if on_copy else "l2")
        assert compulsory.dram.read_bytes == 0
        assert compulsory.dram.copy_pipe_hit_bytes == (1024 if on_copy else 0)
    finally:
        engine.close()

    seed = _op("seed")

    def lower_live(kernel, hardware):
        stage = _read("addressed", 1024, identity=_identity(0, 1024), on_copy=on_copy)
        return lower_leaf_program(_source(kernel, hardware, (stage,)), hardware)

    live = submit_iteration_plan(_plan(hw, seed, op), (seed, op), lower_live)
    try:
        live.engine.advance()
        assert live.engine.serviced["die:0:mte2_aiv"] == 2048
        assert live.engine.serviced.get("die:0:l2", 0.0) == (0 if on_copy else 1024)
    finally:
        live.engine.close()


def test_warm_gm_to_l1_datacopy_retains_copy_pipe_and_l2():
    table = load_primitives("Ascend910_9382")
    assert table is not None
    size = 64 * 1024
    view = AdmissionMemoryView({0: 2 * size})
    _residency_access(view, 0, "allocation", size, sector_bytes=64, pipe="mte2_aic")
    result = lower_primitive(
        "P01_datacopy", {"src": "gm", "dst": "l1", "bytes": size, "tensor_id": "allocation",
                         "reuse_key": {"die": 0, "backing_allocation": "allocation", "tensor_version": 0}},
        table, memory_state=view, allow_uncalibrated_declaration=True,
    )
    stage, = result.stages
    assert stage.work == {"mte2_aic": size, "l2": size}


def test_grouped_builder_distinguishes_equal_sized_activation_and_weight_in_replay():
    hw = _hardware()
    spec = MatrixKernelSpec(m=16, n=16, k=32, grouped=Slot.of(GroupedMatrixParams(group_rows=(16,), group_list_type="none")))
    grouped = _op("grouped", family="grouped_gemm", impl="grouped_gemm", symbol=symbols.GroupedMatmul, spec=spec,
                  inputs=(_port("activation", 1024, "activation_source"), _port("weight", 1024, "weight_source")))
    leaf = GroupedMoeKernel().build_program(grouped, hw)
    loads = tuple(access for stage, _ in leaf.stage_runs() for access in stage.hbm_accesses if access.direction == "read")
    assert [(access.operand_port.value.value, access.logical_bytes) for access in loads] == [
        ("activation", 1024), ("weight", 1024),
    ]
    registry = DefaultLeafFamilyRegistry()
    for resident in ("activation", "weight"):
        seed = _op("seed")

        def lower(op, hardware, resident=resident):
            if op.occurrence_key == grouped.occurrence_key:
                return lower_physical_kernel(op, hardware, registry)
            stage = _read("seed", 1024, identity=_identity(0, 1024, alloc=f"0:0:{resident}_source:out"))
            return lower_leaf_program(_source(op, hardware, (stage,)), hardware)

        replay = build_typed_replay(_plan(hw, seed, grouped), (seed, grouped), lower)
        row = replay.kernels[-1]
        assert (row.l2_hit_bytes, row.hbm_read_bytes) == (1024, 1024)
        assert 0 < row.l_star_us <= row.duration_us
        iteration = submit_iteration_plan(_plan(hw, seed, grouped), (seed, grouped), lower)
        try:
            iteration.engine.advance()
            source = iteration.leaves[0, "grouped"].source
            admitted = iteration.traffic[0, "grouped"].accesses
            for stage, _ in source.stage_runs():
                for access in stage.hbm_accesses:
                    if access.direction == "read":
                        traffic = admitted[id(stage), id(access)]
                        expected = (1024, 0) if access.operand_port.value.value == resident else (0, 1024)
                        assert (traffic.l2_hit_bytes, traffic.dram_bytes) == expected
        finally:
            iteration.engine.close()


def test_grouped_dequant_emits_separate_parameters_and_output_scale():
    hw = _hardware()
    spec = MatrixKernelSpec(m=16, n=32, k=0, dtype_a=DTypeCode.INT32, variant="dequant_swiglu_quant",
                            grouped=Slot.of(GroupedMatrixParams(group_rows=(16,), group_list=(16,))))
    names = ("x", "group_list", "activation_scale", "weight_scale", "bias")
    op = _op("dequant", family="grouped_moe", impl=symbols.DequantSwigluQuant, symbol=symbols.DequantSwigluQuant,
             spec=spec,
             inputs=tuple(
                 replace(_port(name, 256), dtype=DTypeCode.INT64) if name == "group_list" else _port(name, 256)
                 for name in names
             ),
             outputs=(_port("output", 256), _port("output_scale", 64)))
    leaf = GroupedMoeKernel().build_program(op, hw)
    reads = {access.operand_port.value.value for stage, _ in leaf.stage_runs()
             for access in stage.hbm_accesses if access.direction == "read"}
    writes = {access.operand_port.value.value: access.logical_bytes for stage, _ in leaf.stage_runs()
              for access in stage.hbm_accesses if access.direction == "write"}
    assert reads == set(names)
    assert writes == {"output": 256, "output_scale": 64}


def test_vector_and_rotary_emit_real_operand_ports():
    hw = _hardware()
    vector = _op(impl=symbols.AddRmsNorm, symbol=symbols.AddRmsNorm,
                 spec=VectorNormKernelSpec(rows=1, width=512, has_residual_add=True),
                 inputs=tuple(_port(name, 1024) for name in ("x1", "x2", "gamma")),
                 outputs=tuple(_port(name, 1024) for name in ("y", "residual")))
    vector_leaf = VECTOR_DESCRIPTOR.kernel.build_program(vector, hw)
    reads = {access.operand_port.value.value for stage, _ in vector_leaf.stage_runs()
             for access in stage.hbm_accesses if access.direction == "read" and access.operand_port.present}
    writes = {access.operand_port.value.value for stage, _ in vector_leaf.stage_runs()
              for access in stage.hbm_accesses if access.direction == "write" and access.operand_port.present}
    assert reads == {"x1", "x2", "gamma"}
    assert writes == {"y", "residual"}

    abi = "ApplyRotaryPosEmb"
    key = TensorPortContract("key", "ND", DTypeCode.BF16, (1, 1, 128), (1, 1, 128), 256, 256)
    rope = _op("rope", family="rotary", impl=abi, symbol=abi,
               spec=VectorNormKernelSpec(variant="rotary_embedding", rows=1, width=128,
                                         rotary=Slot.of(RotaryParams(128, 128, 1, 128))),
               inputs=(replace(key, port_name="query"), key, *(_port(name, 256) for name in ("cos", "sin"))),
               outputs=tuple(_port(name, 256) for name in ("out_q", "out_k")))
    rotary_leaf = RotaryPhysics().build_program(rope, hw)
    ports = {access.operand_port.value.value for stage, _ in rotary_leaf.stage_runs() for access in stage.hbm_accesses}
    assert ports == {"query", "key", "cos", "sin", "out_q", "out_k"}

    position = TensorPortContract("positions", "ND", DTypeCode.INT64, (1,), (1,), 8, 8)
    cache = TensorPortContract("cos_sin_cache", "ND", DTypeCode.FP32, (1, 128), (1, 128), 512, 512)
    precompute = replace(rope, abi_binding=replace(
        rope.abi_binding, implementation_id=PRECOMPUTE_ABI, aclnn_symbol=PRECOMPUTE_ABI, launch_path="triton",
    ), spec=VectorNormKernelSpec(rows=1, width=128, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32),
        input_ports=(position, cache), output_ports=(replace(cache, port_name="cos_sin_table"),))
    precompute_leaf = RotaryPhysics().build_program(precompute, hw)
    ports = {access.operand_port.value.value for stage, _ in precompute_leaf.stage_runs() for access in stage.hbm_accesses}
    assert ports == {"positions", "cos_sin_cache", "cos_sin_table"}
