# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engine-level tests for addressed L2 pressure, descriptor issue and SDMA contention."""

from dataclasses import replace

import pytest
from _support.kernel_invocation import seal_kernel_probe
from mindie_agent.sim.hub.evaluator import (
    _l2_residency_view,
    _with_launch_floor,
    submit_iteration_plan,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    PipeWorkTerm,
    ResourceWorkTerms,
    StageRole,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.cache_path import CacheGeometry, CachePolicy, CacheState
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsDescriptorQueue,
    SubmissionPolicy,
    framework_dispatch_proxy_ms,
)
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
    VisibilityContract,
)
from mindie_agent.sim.primitives.loader import load_primitives

_MIB = 1024 * 1024
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _hardware(*, capacity=16 * _MIB, write_allocate=True):
    hw = resolve_hardware_env(_A3)
    arch = replace(hw.microarch.value, l2_bytes=capacity, l2_effective_fraction=1, write_allocate=write_allocate)
    return replace(hw, microarch=Slot.of(arch), rate_overlay=EMPTY_SLOT,
                   primitive_binding=replace(hw.primitive_binding, dispatch_envelope=EMPTY_SLOT))


def _port(name, size, producer=""):
    return TensorPortContract(name, "ND", DTypeCode.UINT8, (size,), (size,), size, size,
                              producer_op_id=producer, producer_port_name="output" if producer else "")


def _op(name, *, stream=0, inputs=(), outputs=(), family="matrix", streaming=False, capture="eager"):
    abi = ResolvedAbiCapability("gemm", "aclnnMm", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp((0, 0, 0, name), (name,), family, abi, (), (),
                            MatrixKernelSpec(l2_weight_cache_disable=streaming),
                            0, EMPTY_SLOT, stream, capture, (), (), input_ports=inputs, output_ports=outputs)


def _source(op, stage, *, waves=0):
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, "gemm", "aclnnMm", "AIV",
        CaptureEligibility(True, op.capture_mode, "device_kernel"), TheoreticalLowerBound(0, 0, 0),
    )
    tile = (TileWaveSpec(1, (0, 1), (WavePhaseSpec("panels", (stage,), repeat_count=waves),)),) if waves else ()
    return LeafExecutionProgram(
        op.occurrence_key, op.family, "gemm", "periodic_waves" if waves else "dag", stage.work, lineage,
        StreamOverlapContract(op.stream_id, "compute_main"), stages=() if waves else (stage,), tile_waves=tile,
    )


def _run(hw, ops, sources, *, table=EMPTY_SLOT):
    plan = seal_kernel_probe(PhysicalKernelPlan("logical", hw, "test", "rewrite", ((0, ops),), (), ()),
                             submission=SubmissionPolicy(device_only=True))

    def lower(op, hardware):
        return lower_leaf_program(sources[op.occurrence_key[-1]], hardware)

    scheduled = submit_iteration_plan(plan, ops, lower, primitive_table=table)
    scheduled.engine.advance()
    return scheduled


def _read(port, size, *, hits=0, coupled=False, bypass=False):
    pipe = "mte2_aic" if coupled else "mte2_aiv"
    access = DirectionalHbmAccess(0, "read", size, size, hits, size - hits, 32, size - hits, pipe,
                                  l2_bypass=bypass, operand_port=Slot.of(PortName(port)))
    work = ResourceWorkTerms(aic_flops=(("bf16", 1e6),) if coupled else (), hbm_read_bytes=size - hits,
                             l2_bytes=hits)
    return LeafStageSpec("gm_read", work, coupled=coupled, hbm_accesses=(access,), stage_role=StageRole.GM_READ)


def _ledger(scheduled, name):
    key = (0, name)
    return scheduled.traffic[key].settle(scheduled.events[key][2])[1]


def _pattern(label, size, *, policy="normal", write=False, private=False):
    return MemoryAccessPattern(
        label, 0, 0, 0, "write" if write else "read", "mte3" if write else "mte2_aic", size,
        AddressRunPlan((AddressRun(0, 1, size, size),)), reuse_key=Slot.of(ReuseKey(0, label, 0)),
        visibility=VisibilityContract(private_workspace=private), cache_policy=policy,
    )


def test_streaming_reads_tags_without_fill_and_normal_sweep_evicts_dirty_lines():
    size = 2 * _MIB
    view = _l2_residency_view(_hardware(), (0,), EMPTY_SLOT)
    activation = _pattern("activation", size, write=True, private=True)
    assert view.admit_access(activation) == (size, 0)
    assert view.admit_access(_pattern("activation", size, policy="streaming")) == (size, 0)
    streaming = _pattern("weight", 200 * _MIB, policy="streaming")
    assert view.admit_access(streaming) == (0, 200 * _MIB)
    assert not view.is_resident(streaming.reuse_key.value)
    assert view.is_resident(activation.reuse_key.value)
    assert not view.pending_writebacks(0)
    view.admit_access(replace(streaming, cache_policy="normal"))
    assert not view.is_resident(activation.reuse_key.value)
    assert [row.bytes for row in view.drain_writebacks(0)] == [size]
    assert not view.drain_writebacks(0)


def test_write_allocate_inherits_hardware_without_warming_disabled_writes():
    view = _l2_residency_view(_hardware(write_allocate=False), (0,), EMPTY_SLOT)
    write = _pattern("output", 512, write=True)
    assert view.admit_access(write) == (0, 512)
    assert view.admit_access(_pattern("output", 512)) == (0, 512)
    assert view.admit_access(_pattern("output", 512)) == (512, 0)


@pytest.mark.parametrize("eta", [0.5, 1.0, 1.2])
def test_raw_capacity_bounds_p05_at_samples_and_between_while_two_streams_share(eta):
    raw = 16 * _MIB
    view = AdmissionMemoryView(
        {0: int(eta * raw)}, raw_l2_bytes_by_die={0: raw},
        ws_sweep={raw: 100.0, 2 * raw: 90.0, 4 * raw: 20.0},
    )
    usable = int(raw * min(eta, 1.0))
    assert view.effective_l2_bytes(0) == usable
    assert view._hit_fraction(raw, usable, die=0) == pytest.approx(min(1, eta))
    for size in (raw, 3 * raw // 2, 2 * raw, 3 * raw, 4 * raw):
        assert 0 <= view._hit_fraction(size, usable, die=0) <= min(1, usable / size)
    assert view.enter_stream(0, "main") == usable
    assert view.enter_stream(0, "aux") == usable // 2
    assert view._hit_fraction(raw, usable // 2, die=0) <= usable / (2 * raw)
    assert view.exit_stream(0, "aux") == usable
    assert view.exit_stream(0, "main") == usable
    assert view.active_stream_count(0) == 0


def test_four_layers_streaming_weights_keep_activations_hot_under_coupled_gm_pressure():
    activation, weight = 2 * _MIB, 200 * _MIB

    def replay(streaming):
        ops, sources = [], {}
        for layer in range(4):
            norm = _op(f"norm{layer}", inputs=(_port("x", activation, "residual"),), family="rmsnorm")
            gemm = _op(f"gemm{layer}", inputs=(_port("weight", weight),), streaming=streaming)
            ops.extend((norm, gemm))
            sources[f"norm{layer}"] = _source(norm, _read("x", activation))
            sources[f"gemm{layer}"] = _source(gemm, _read("weight", weight, coupled=True))
        result = _run(_hardware(), tuple(ops), sources)
        assert result.engine.admission_memory_view.value.active_stream_count(0) == 0
        hits = sum(_ledger(result, f"norm{i}").l2_hit_bytes for i in range(4))
        assert result.engine.delivered["hbm_read@d0"] == 4 * (weight + activation) - hits
        return hits

    assert replay(False) == 0
    assert replay(True) == 3 * activation


@pytest.mark.parametrize("bypass", [True, False])
def test_mx_wave_footprint_evicts_without_repricing_intra_op_hits(bypass):
    size = 2 * _MIB
    x = _port("x", size, "external")
    warm, read = (_op(name, inputs=(x,)) for name in ("warm", "read"))
    matrix = _op("mx", inputs=(_port("weight", 32 * _MIB),), family="mx_quant_matrix")
    sources = {
        "warm": _source(warm, _read("x", size)),
        "mx": _source(matrix, _read("weight", 32 * _MIB, hits=0 if bypass else 16 * _MIB, bypass=bypass), waves=2),
        "read": _source(read, _read("x", size)),
    }
    result = _run(_hardware(), (warm, matrix, read), sources)
    assert _ledger(result, "read").l2_hit_bytes == (size if bypass else 0)
    billed = 4 * (32 if bypass else 16) * _MIB
    assert result.engine.delivered["hbm_read@d0"] == size + billed + (0 if bypass else size)
    if not bypass:
        service = _ledger(result, "mx")
        assert (service.l2_hit_bytes, service.read_bytes) == (64 * _MIB, 64 * _MIB)


@pytest.mark.parametrize("sku", [_A3, _A5])
def test_p15_mixed_floor_and_same_die_aclgraph_fifo_share_one_physical_issue_port(sku):
    hw = resolve_hardware_env(sku)
    table = Slot.of(load_primitives(sku))
    params = table.value.cell("P15_rts_stars").parameters
    interval = params["aclgraph_replay_issue_ns"] / 1e6
    assert StarsDescriptorQueue.replay_issue_ms(EMPTY_SLOT, table) == interval
    ops = tuple(_op(f"k{i}", stream=i, capture="aclgraph_full") for i in range(3))
    stage = LeafStageSpec("mixed", ResourceWorkTerms(aic_flops=(("bf16", 128),), aiv_ops=64))
    sources = {op.occurrence_key[-1]: _source(op, stage) for op in ops}
    mixed = _with_launch_floor(sources["k0"], hw.dispatch_envelope, 0.0, primitive_table=table)
    assert mixed.floor.minimum_ms == pytest.approx(params["min_kernel_floor_mix_ns"] / 1e6)
    result = _run(hw, ops, sources, table=table)
    assert len(result.dispatch) == 1
    assert sorted(item[0].time for item in result.events.values()) == pytest.approx(
        [interval, 2 * interval, 3 * interval],
    )
    assert result.engine.serviced["die:0:stars_issue"] == pytest.approx(3 * interval)


def test_p15_eager_proxy_is_a_partition_of_the_measured_host_cost():
    envelope = resolve_hardware_env(_A3).dispatch_envelope
    proxy = Slot.of(framework_dispatch_proxy_ms(envelope))
    for burst, expected in ((False, envelope.value.host_submit_ms), (True, envelope.value.host_submit_burst_ms)):
        framework, host = SubmissionPolicy().host_launch_terms(envelope=envelope, burst=burst, framework_default=proxy)
        assert framework + host == pytest.approx(expected)
        assert min(framework, host) >= 0
    assert SubmissionPolicy(device_only=True).host_launch_terms(envelope=envelope) == (0, 0)


def test_sdma_and_gemm_share_hbm_bus_with_each_endpoint_counted_once():
    hw, size = _hardware(), 32 * _MIB
    send = _op("send", stream=0)
    gemm = _op("gemm", stream=1, inputs=(_port("weight", size),))
    wire = LeafStageSpec("exchange", ResourceWorkTerms(
        hbm_read_bytes=size, hbm_write_bytes=size, extended=(PipeWorkTerm("sdma", size, "bytes"),),
    ), coupled=True, stage_role=StageRole.WIRE_EXCHANGE)
    sources = {"send": _source(send, wire), "gemm": _source(gemm, _read("weight", size, coupled=True))}
    result = _run(hw, (send, gemm), sources)
    engine = result.engine
    assert engine.serviced["die:0:sdma"] == size
    assert engine.delivered["hbm_read@d0"] == 2 * size
    assert engine.delivered["hbm_write@d0"] == size
    assert 0 < engine.resources["die:0:sdma"].rate <= engine.resources["die:0:hbm"].rate
    assert result.completion[0, "send"].time >= size / engine.resources["die:0:sdma"].rate
    assert result.completion[0, "gemm"].time > size / (hw.microarch.value.hbm_read_gbps * 1e6)


def test_cache_path_streaming_keeps_dirty_lines_and_skips_new_line_allocations():
    cache = CacheState(CacheGeometry(capacity_bytes=512))
    cache.access("kv", 256, write=True, policy=CachePolicy(write_policy="write_back"))
    streamed = cache.access("kv", 1024, policy=CachePolicy(read_policy="streaming"))
    assert streamed.cache_read_bytes == 256
    assert streamed.hbm_read_bytes == 768
    assert streamed.fill_bytes == streamed.writeback_bytes == streamed.evicted_bytes == 0
    cache.access("weight", 4096, policy=CachePolicy(read_policy="streaming"))
    assert cache.resident("weight") == (0, 0)
    assert cache.dirty_bytes == cache.resident_bytes == 256
    direct = cache.access("scratch", 256, write=True, policy=CachePolicy(write_allocate=False))
    assert direct.direct_write_bytes == 256
    assert direct.fill_bytes == 0


def test_paged_history_is_not_a_hit_on_the_newly_appended_slice():
    append, history = 512, 20 * _MIB
    reader = _op("reader", family="attention", inputs=(_port("kv_cache", append, "cache"),))
    warm = _op("warm", inputs=(_port("x", append, "cache"),))
    result = _run(_hardware(), (warm, reader), {
        "warm": _source(warm, _read("x", append)),
        "reader": _source(reader, _read("kv_cache", history)),
    })
    assert _ledger(result, "reader").read_bytes == history
    assert result.engine.delivered["hbm_read@d0"] == append + history


def test_dirty_eviction_from_a_coupled_read_is_visible_to_the_next_consumer():
    size = 512
    source = _op("producer", outputs=(_port("output", size),))
    pressure = _op("scan", inputs=(_port("weight", 4 * size),))
    reader = _op("reader", inputs=(_port("x", size, "producer"),))
    store = LeafStageSpec("output", hbm_accesses=(
        DirectionalHbmAccess(0, "write", size, size, 0, size, 32, size, "mte3"),
    ), stage_role=StageRole.DMA_WRITE)
    result = _run(_hardware(capacity=size), (source, pressure, reader), {
        "producer": _source(source, store),
        "scan": _source(pressure, _read("weight", 4 * size, coupled=True)),
        "reader": _source(reader, _read("x", size)),
    })
    assert _ledger(result, "producer").write_bytes == 0
    assert _ledger(result, "scan").writeback_bytes == size
    assert _ledger(result, "reader").read_bytes == size
    assert result.engine.delivered["hbm_write@d0"] == size


def test_coupled_cross_op_hits_keep_compute_charged_once_and_release_the_stream():
    size = 2 * _MIB
    reader = _op("hot", inputs=(_port("x", size, "persistent_input"),))
    warm = _op("warm", inputs=reader.input_ports)
    result = _run(_hardware(), (warm, reader), {
        "warm": _source(warm, _read("x", size)),
        "hot": _source(reader, _read("x", size, coupled=True)),
    })
    assert result.engine.delivered["hbm_read@d0"] == size
    assert result.engine.serviced["die:0:cube"] > 0
    assert _ledger(result, "hot").l2_hit_bytes == size
    assert result.engine.admission_memory_view.value.active_stream_count(0) == 0
